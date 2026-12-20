"""Offline fitted Q-learning on a finite-horizon FD001 fleet simulator."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

N, H, STEP = 6, 10, 6
SENSORS = np.array([2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]) + 4
SHA = '963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8'


def prepare(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected FD001 training file")
    data = np.loadtxt(path)
    histories = [data[data[:, 0] == i] for i in range(1, 101)]
    ids = np.random.default_rng(42).permutation(100)
    fit, holdout = np.sort(ids[:75]), np.sort(ids[75:])
    raw = np.vstack([histories[i] for i in fit])[:, SENSORS]
    lengths = np.array(list(map(len, histories)))
    mean, sd = raw.mean(0), raw.std(0)
    features = np.zeros((100, lengths.max(), 29), np.float32)
    for i, a in enumerate(histories):
        z = (a[:, SENSORS] - mean) / sd
        cs = np.vstack([np.zeros(14), z.cumsum(axis=0)])
        end = np.arange(1, len(a) + 1)
        def trailing(k):
            start = np.maximum(0, end - k)
            return (cs[end] - cs[start]) / (end - start)[:, None]
        features[i, :len(a)] = np.column_stack([end / 200, trailing(5), trailing(30)])
    return fit, holdout, features, lengths


def sample(pool, lengths, count, seed):
    rng = np.random.default_rng(seed)
    ids = np.array([rng.choice(pool, N, replace=False) for _ in range(count)])
    age = rng.integers(30, lengths[ids])
    return ids, age, lengths[ids] - age


def scenarios(pool, x, lengths, count, seed, device):
    ids, age, life = sample(pool, lengths, count, seed)
    t = np.arange(H)[None, :, None] * STEP
    remaining = life[:, None] - t
    indices = np.minimum(age[:, None]+t, lengths[ids][:, None]) - 1
    features = x[ids[:, None], indices]
    features[remaining <= 0] = 0
    return (torch.tensor(features, device=device), torch.tensor(remaining, device=device),
            ids, age, life)


class Policy(nn.Module):
    """Shared per-engine encoder plus a permutation-invariant fleet context."""
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(29, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU())
        self.risk = nn.Linear(32, 1)
        self.wait = nn.Sequential(nn.Linear(33, 48), nn.SiLU(), nn.Linear(48, 1))
        self.delta = nn.Sequential(nn.Linear(65, 48), nn.SiLU(), nn.Linear(48, 1))

    def forward(self, f, active, time):
        z = self.encode(f)
        context = torch.cat(((z * active[..., None]).sum(1), (1 - time[:, None].float()/H)), 1)
        wait = self.wait(context)
        changes = self.delta(torch.cat((z, context[:, None].expand(-1, N, -1)), -1)).squeeze(-1)
        q = torch.cat([wait, wait + changes], 1)
        return q, self.risk(z).squeeze(-1)


def transitions(active, r):
    """Cost and survivor mask for every counterfactual action, 0 = wait."""
    service = torch.eye(N+1, device=r.device, dtype=torch.bool)[:, 1:]
    available = torch.cat([torch.ones_like(active[:, :1]), active], 1)
    left = active[:, None] & ~service
    failed = left & (r[:, None] <= STEP)
    costs = 8 * failed.sum(-1) + (service * (1 + .02*r.clamp(0,100))[:, None]).sum(-1)
    return costs, left & ~failed, available


def fit_policy(f, r, seed=17, steps=1800, batch=384):
    torch.manual_seed(seed)
    model = Policy().to(f.device)
    target = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    log = []
    for step in range(steps):
        idx = torch.randint(len(f), (batch,), device=f.device)
        t = torch.randint(H, (batch,), device=f.device)
        life = r[idx, t]
        # Counterfactual subsets correspond to up to t earlier preventive services.
        order = torch.rand(batch, N, device=f.device).argsort(1)
        k = (torch.rand(batch, 1, device=f.device) * (t[:, None].clamp_max(N-1)+1)).long()
        active = (life > 0) & (order >= k)
        costs, after, legal = transitions(active, life)
        q, hazard = model(f[idx, t], active, t)
        with torch.no_grad():
            next_f = f[idx, (t+1).clamp_max(H-1)][:, None].expand(-1, N+1, -1, -1)
            alive = after.flatten(0, 1)
            future, _ = target(next_f.flatten(0,1), alive, (t+1).repeat_interleave(N+1))
            future[:, 1:].masked_fill_(~alive, torch.inf)
            value = future.min(1).values.reshape(batch, N+1)
            bellman = costs + torch.where((t[:, None] < H-1) & after.any(-1), value, 0.)
        td = ((q - bellman).square() * legal).sum() / legal.sum()
        bce = F.binary_cross_entropy_with_logits(hazard, (life <= STEP).float(), reduction='none')
        loss = td + 3 * (bce * active).sum() / active.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        opt.step()
        if (step+1) % 60 == 0:
            target.load_state_dict(model.state_dict())
        if (step+1) % 200 == 0:
            log.append([step+1, float(td.detach()), float(loss.detach())])
            print(log[-1], flush=True)
    return model.eval(), log


def oracle(life):
    """Exact minimum future cost by backward induction over all 64 active masks."""
    b = len(life)
    bits = 1 << np.arange(N)
    masks = np.arange(1 << N)
    valid = (masks[:, None] & bits) > 0
    future = np.zeros((b, len(masks)))
    choices = []
    for t in reversed(range(H)):
        r = life - t*STEP
        safe = ((r > STEP) * bits).sum(1)
        next_mask = safe[:, None] & masks
        base = 8 * ((r[:, None] <= STEP) & valid).sum(-1)
        q = [base + np.take_along_axis(future, next_mask, 1)]
        for j in range(N):
            c = 1 + .02 * np.clip(r[:, j],0,100) - 8*(r[:, j] <= STEP)
            v = base + c[:, None] + np.take_along_axis(future, next_mask & ~bits[j], 1)
            q.append(np.where(valid[None, :, j], v, np.inf))
        choices.append(np.argmin(q, axis=0))
        future = np.min(q, axis=0)
    return future[:, -1], choices[::-1]


@torch.no_grad()
def evaluate(model, data):
    f, r, ids, ages, life = data
    optima, plan = oracle(life)
    b, device = len(f), f.device
    risk = model.risk(model.encode(f)).squeeze(-1).sigmoid().cpu().numpy()
    actions, scores, events = {}, {}, {}
    for method in ('wait','age','myopic','learned','oracle'):
        active = torch.ones(b,N,dtype=torch.bool,device=device)
        cost = torch.zeros(b,device=device)
        failures = torch.zeros_like(cost)
        history = []
        for t in range(H):
            c, after, legal = transitions(active, r[:, t])
            q, logits = model(f[:, t], active, torch.full((b,),t,device=device))
            if method == 'learned':
                a = q.masked_fill(~legal,torch.inf).argmin(-1)
            elif method == 'oracle':
                mask = (active.cpu().numpy()*(1 << np.arange(N))).sum(-1)
                a = torch.tensor(plan[t][np.arange(b),mask],device=device)
            elif method == 'wait':
                a = torch.zeros(b,dtype=torch.long,device=device)
            else:
                score = logits.sigmoid() if method == 'myopic' else f[:, t, :, 0]*200
                best, slot = score.masked_fill(~active,-torch.inf).max(-1)
                a = torch.where(best >= (.15 if method == 'myopic' else 150), slot + 1, 0)
            ix = torch.arange(b,device=device)
            cost += c[ix, a]
            nxt = after[ix, a]
            failures += active.sum(1) - nxt.sum(1) - (a>0).long()
            active = nxt
            history.append(a.cpu().numpy())
        actions[method] = np.stack(history,axis=1)
        scores[method] = cost.cpu().numpy().round(2)
        events[method] = failures.cpu().numpy()
    np.testing.assert_allclose(optima, scores['oracle'], atol=1e-4)
    assert all(np.all(x + 1e-4 >= optima) for x in scores.values())
    summary = {k:dict(cost=float(v.mean()),failures=float(events[k].mean()),
                      services=float((actions[k]>0).sum(1).mean())) for k,v in scores.items()}
    replays = [dict(ages=ages[i].tolist(), life=life[i].tolist(),risk=risk[i].round(5).tolist(),
                    actions={k:v[i].tolist() for k,v in actions.items() if k!='myopic'},
                    costs={k:round(float(v[i]),2) for k,v in scores.items() if k!='myopic'}) for i in range(12)]
    result = dict(summary=summary,engine_ids=(ids+1).tolist(),ages=ages.tolist(),
                  costs={k:[round(float(v),2) for v in vals] for k,vals in scores.items()},
                  actions={k:v.tolist() for k,v in actions.items()})
    return result, replays


def main():
    path = next(Path('/kaggle/input').rglob('train_FD001.txt'))
    fit, holdout, x, lengths = prepare(path)
    device = torch.device('cuda')
    train = scenarios(fit,x,lengths,8192,120,device)
    test = scenarios(holdout,x,lengths,512,121,device)
    model, log = fit_policy(*train[:2])
    result, replays = evaluate(model,test)
    result.update(training_curve=log, fit_ids=(fit+1).tolist(), test_ids=(holdout+1).tolist(),
                  gpu=torch.cuda.get_device_name(), torch_version=torch.__version__, numpy_version=np.__version__)
    print(result['summary'],flush=True)
    out = Path('/kaggle/working')
    (out/'benchmark.json').write_text(json.dumps(result, allow_nan=False))
    (out/'replays.json').write_text(json.dumps(replays, allow_nan=False))
    np.savez_compressed(out/'policy.npz',**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})


if __name__=='__main__':
    main()
