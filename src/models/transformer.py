import numpy as np
import torch
import time
from chronos import BaseChronosPipeline


def load_chronos(model_name='amazon/chronos-bolt-small'):
    pipeline = BaseChronosPipeline.from_pretrained(
        model_name,
        device_map='cpu',
        torch_dtype=torch.float32
    )
    return pipeline


def predict_chronos(pipeline, full_series, test_size, context_len=132):
    train_size = len(full_series) - test_size
    preds, lowers, uppers = [], [], []
    times = []

    for i in range(test_size):
        ctx_start = max(0, train_size + i - context_len)
        ctx_end   = train_size + i
        context   = full_series[ctx_start:ctx_end]

        ctx_tensor = torch.tensor(context, dtype=torch.float32).unsqueeze(0)

        t0 = time.time()
        with torch.no_grad():
            quantiles, mean = pipeline.predict_quantiles(
                inputs=ctx_tensor,
                prediction_length=1,
                quantile_levels=[0.1, 0.5, 0.9]
            )
        times.append((time.time() - t0) * 1000)

        preds.append(float(np.clip(quantiles[0, 0, 1].numpy(), 0, None)))
        lowers.append(float(np.clip(quantiles[0, 0, 0].numpy(), 0, None)))
        uppers.append(float(np.clip(quantiles[0, 0, 2].numpy(), 0, None)))

    return (
        np.array(preds),
        np.array(lowers),
        np.array(uppers),
        float(np.mean(times))
    )


def few_shot_finetune(pipeline, train_series, context_len=132, steps=150, lr=1e-5, batch_size=4):
    import copy
    import torch.nn.functional as F
    from torch.optim import AdamW
    from torch.utils.data import Dataset, DataLoader

    class WindowDataset(Dataset):
        def __init__(self, series, ctx, pred):
            self.s    = torch.tensor(series, dtype=torch.float32)
            self.ctx  = ctx
            self.pred = pred

        def __len__(self):
            return len(self.s) - self.ctx - self.pred + 1

        def __getitem__(self, i):
            return self.s[i:i+self.ctx], self.s[i+self.ctx:i+self.ctx+self.pred]

    model_pred_len = pipeline.model.chronos_config.prediction_length

    ft_pipeline = copy.deepcopy(pipeline)
    ft_model    = ft_pipeline.model
    ft_model.train()
    for p in ft_model.parameters():
        p.requires_grad_(True)

    dataset = WindowDataset(train_series, context_len, model_pred_len)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    optimizer = AdamW(ft_model.parameters(), lr=lr, weight_decay=1e-4)

    losses = []
    step   = 0
    done   = False

    while not done:
        for x_batch, y_batch in loader:
            optimizer.zero_grad()

            scale  = x_batch.abs().mean(dim=-1, keepdim=True).clamp(min=1e-8)
            x_norm = x_batch / scale

            output = ft_model(context=x_norm)

            if hasattr(output, 'quantile_preds'):
                mid      = output.quantile_preds.shape[1] // 2
                mean_out = output.quantile_preds[:, mid, :]
            else:
                mean_out = output[0]
                if mean_out.dim() == 3:
                    mean_out = mean_out[:, mean_out.shape[1] // 2, :]

            mean_out = mean_out * scale.squeeze(-1)
            loss = F.mse_loss(mean_out, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ft_model.parameters(), 1.0)
            optimizer.step()

            losses.append(loss.item())
            step += 1

            if step % 25 == 0:
                print(f'  step {step:4d}/{steps}  loss={loss.item():.4f}')

            if step >= steps:
                done = True
                break

    ft_model.eval()
    return ft_pipeline, losses
