"""Compare the same spline logistic regression with and without cross-terms."""
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import SplineTransformer, StandardScaler

from benchmark import metrics
from representations import SOURCE

OUT = Path(__file__).resolve().parent
FEATURES = ["motion_early_arm", "elapsed_middle_wrist"]
STRENGTHS = (.03, .1, .3, 1., 3., 10.)


class Design:
    def __init__(self, x, domain, adjusted):
        self.adjusted = adjusted
        self.spline = SplineTransformer(n_knots=3, degree=1, knots="quantile", include_bias=False).fit(x)
        self.scale = StandardScaler().fit(self.spline.transform(x))
        main = self.main(x)
        self.cross_scale = StandardScaler().fit(self.cross(main))

    def main(self, x):
        return self.scale.transform(self.spline.transform(x))

    @staticmethod
    def cross(main):
        return (main[:, :2, None] * main[:, None, 2:]).reshape(-1, 4)

    def transform(self, x, domain, interaction):
        main = self.main(x)
        columns = [main]
        if self.adjusted:
            environment = (domain == "sim").astype(float)[:, None]
            columns += [environment, main * environment]
        if interaction:
            columns.append(self.cross_scale.transform(self.cross(main)))
        return np.column_stack(columns)


def fit(design, x, y, domain, interaction, c):
    return LogisticRegression(C=c, max_iter=500, tol=1e-6).fit(design.transform(x, domain, interaction), y)


def loss(y, probability):
    p = np.where(y, probability, 1 - probability)
    return -np.log(np.clip(p, 1e-12, 1))


def tuned_strengths(x, y, domain, groups, adjusted, seed):
    splitter = StratifiedKFold(4, shuffle=True, random_state=seed)
    losses = np.zeros((2, len(STRENGTHS)))
    for tr, va in splitter.split(x, groups):
        design = Design(x[tr], domain[tr], adjusted)
        for kind in (0, 1):
            train = design.transform(x[tr], domain[tr], kind)
            test = design.transform(x[va], domain[va], kind)
            for i, c in enumerate(STRENGTHS):
                model = LogisticRegression(C=c, max_iter=500, tol=1e-6).fit(train, y[tr])
                losses[kind, i] += loss(y[va], model.predict_proba(test)[:, 1]).sum()
    return [STRENGTHS[i] for i in losses.argmin(axis=1)]


def evaluate(data, train, test, adjusted, seed, stage, fold):
    x = data[FEATURES].to_numpy()
    y = data.label.eq("success").to_numpy()
    domain = data.domain.to_numpy()
    strata = (data.domain + "/" + data.label).to_numpy()
    selected = tuned_strengths(x[train], y[train], domain[train], strata[train], adjusted, seed)
    design = Design(x[train], domain[train], adjusted)
    for protocol, choices in (("tuned", selected), ("both_C1", (1., 1.))):
        for kind, c in enumerate(choices):
            model = fit(design, x[train], y[train], domain[train], kind, c)
            p = model.predict_proba(design.transform(x[test], domain[test], kind))[:, 1]
            for index, value in zip(test, p):
                yield {"stage": stage, "fold": fold, "index": index, "adjusted": adjusted,
                       "protocol": protocol, "model": ("interaction" if kind else "additive"),
                       "C": c, "p_success": value}


def stratified_bootstrap(groups, seed, n):
    rng = np.random.default_rng(seed)
    blocks = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    return np.concatenate([rng.choice(block, (n, len(block)), replace=True) for block in blocks], axis=1)


def summarize(data, predictions):
    scores = []
    keys = ["stage", "repeat", "adjusted", "protocol", "model"]
    for vals, group in predictions.groupby(keys):
        index = group["index"].to_numpy()
        p = group.p_success.to_numpy()
        predicted = np.where(p >= .5, "success", "fail")
        scores.append(dict(zip(keys, vals), log_loss=loss(data.label.iloc[index].eq("success"), p).mean(),
                           **metrics(data, index, predicted)))
    pd.DataFrame(scores).to_csv(OUT / "interaction_check_metrics.csv", index=False)
    intervals = []
    held = predictions[predictions.stage.eq("reference19")]
    for (adjusted, protocol), group in held.groupby(["adjusted", "protocol"]):
        p = group.pivot(index="index", columns="model", values="p_success")
        cases = data.iloc[p.index]
        y = cases.label.eq("success").to_numpy()
        draws = stratified_bootstrap((cases.domain + "/" + cases.label).to_numpy(), 441, 5000)
        a, b = p.additive.to_numpy(), p.interaction.to_numpy()
        for metric, diff in (("log_loss", loss(y, b) - loss(y, a)),
                             ("accuracy", ((b >= .5) == y).astype(float) - ((a >= .5) == y))):
            lo, hi = np.quantile(diff[draws].mean(axis=1), [.025, .975])
            intervals.append(dict(adjusted=adjusted, protocol=protocol, metric=metric,
                                  delta=diff.mean(), low=lo, high=hi))
    pd.DataFrame(intervals).to_csv(OUT / "interaction_check_reference_intervals.csv", index=False)


def effect_inputs(dev):
    for domain in ("real", "sim"):
        cases = dev.loc[dev.domain.eq(domain), FEATURES].to_numpy()
        early = np.quantile(cases[:, 0], [.25, .75])
        high_arm = cases[:, 0] >= np.median(cases[:, 0])
        wrist_bounds = [np.quantile(cases[group, 1], [.2, .8]) for group in (~high_arm, high_arm)]
        low = max(interval[0] for interval in wrist_bounds)
        high = min(interval[1] for interval in wrist_bounds)
        support = [sum(group & (cases[:, 1] >= low) & (cases[:, 1] <= high)) for group in (~high_arm, high_arm)]
        yield domain, early, low, high, support


def effects(dev):
    x = dev[FEATURES].to_numpy()
    y = dev.label.eq("success").to_numpy()
    domain = dev.domain.to_numpy()
    strata = (dev.domain + "/" + dev.label).to_numpy()
    bootstrap = stratified_bootstrap(strata, 317, 800)
    contrasts, curves = [], []
    for adjusted in (False, True):
        c_values = tuned_strengths(x, y, domain, strata, adjusted, 31042)
        for kind, c in enumerate(c_values):
            estimates = []
            for indices in np.vstack([np.arange(len(x)), bootstrap]):
                design = Design(x[indices], domain[indices], adjusted)
                model = fit(design, x[indices], y[indices], domain[indices], kind, c)
                estimates.append((design, model))
            for environment, arm, low, high, support in effect_inputs(dev):
                wrist = np.linspace(low, high, 60)
                grid = np.column_stack((np.repeat(arm, len(wrist)), np.tile(wrist, 2)))
                domains = np.repeat(environment, len(grid))
                logits = np.array([model.decision_function(design.transform(grid, domains, kind))
                                   for design, model in estimates]).reshape(-1, 2, len(wrist))
                # The additive model has equal wrist effects on the log-odds scale.
                wrist_effect = logits[:, :, -1] - logits[:, :, 0]
                change = wrist_effect[:, 1] - wrist_effect[:, 0]
                probabilities = expit(logits[0])
                low_ci, high_ci = np.quantile(change[1:], [.025, .975])
                name = "interaction" if kind else "additive"
                contrasts.append(dict(adjusted=adjusted, model=name, domain=environment,
                                      arm_low=arm[0], arm_high=arm[1], wrist_from=low, wrist_to=high,
                                      support_low_arm=support[0], support_high_arm=support[1],
                                      wrist_log_odds_low_arm=wrist_effect[0, 0], wrist_log_odds_high_arm=wrist_effect[0, 1],
                                      difference_log_odds=change[0], ci_low=low_ci, ci_high=high_ci,
                                      wrist_probability_low_arm=np.diff(probabilities[0, [0, -1]])[0],
                                      wrist_probability_high_arm=np.diff(probabilities[1, [0, -1]])[0]))
                for arm_label, line in zip(("lower arm speed", "higher arm speed"), logits[0]):
                    curves.extend(dict(adjusted=adjusted, model=name, domain=environment, arm=arm_label,
                                       wrist=w, wrist_log_odds=z-line[0], p_success=expit(z))
                                  for w, z in zip(wrist, line))
    pd.DataFrame(contrasts).to_csv(OUT / "interaction_check_effects.csv", index=False)
    pd.DataFrame(curves).to_csv(OUT / "interaction_check_curves.csv", index=False)


def plot_effects():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    curves = pd.read_csv(OUT / "interaction_check_curves.csv")
    primary = curves[~curves.adjusted]
    figure, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for axis, (domain, values) in zip(axes, primary.groupby("domain")):
        additive = values[values.model.eq("additive") & values.arm.eq("lower arm speed")]
        axis.plot(additive.wrist, additive.wrist_log_odds, "--", color="#555d6c", label="Additive: same wrist effect")
        for arm, color in (("lower arm speed", "#236baf"), ("higher arm speed", "#b74c25")):
            line = values[values.model.eq("interaction") & values.arm.eq(arm)]
            axis.plot(line.wrist, line.wrist_log_odds, color=color, label=f"Interaction: {arm}")
        axis.axhline(0, color="#a7aab1", linewidth=.7)
        axis.grid(axis="y", alpha=.2)
        axis.set_title("Real robot" if domain == "real" else "Simulation")
        axis.set_xlabel("Middle wrist speed index")
    axes[0].set_ylabel("Change in success log-odds\n(relative to the lowest wrist value shown)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8.5)
    figure.tight_layout(rect=(0, 0, 1, .89))
    figure.savefig(OUT / "interaction_check_plot.png", dpi=170)
    plt.close(figure)


def main():
    root = SOURCE / "results/preprocessing"
    development = pd.read_csv(root / "features.csv")
    reference = pd.read_csv(root / "test_features.csv")
    data = pd.concat([development, reference], ignore_index=True)
    assert data.episode_key.is_unique and data[FEATURES].notna().all().all()
    dev = np.arange(len(development))
    held = np.arange(len(development), len(data))
    strata = (development.domain + "/" + development.label).to_numpy()
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=31042)
    predictions = []
    for adjusted in (False, True):
        for fold, (train, test) in enumerate(cv.split(dev, strata)):
            predictions.extend(evaluate(data, train, test, adjusted, 8200 + fold, "development72", fold))
        predictions.extend(evaluate(data, dev, held, adjusted, 31042, "reference19", 0))
    for environment in ("real", "sim"):
        indices = dev[development.domain.eq(environment)]
        for fold, (train, test) in enumerate(cv.split(indices, strata[indices])):
            predictions.extend(evaluate(data, indices[train], indices[test], False, 8200 + fold,
                                        f"{environment}_only_development", fold))
    frame = pd.DataFrame(predictions)
    frame["repeat"] = frame.fold // 5
    frame["episode_key"] = data.episode_key.to_numpy()[frame["index"]]
    frame.to_csv(OUT / "interaction_check_predictions.csv", index=False)
    summarize(data, frame)
    effects(development)
    plot_effects()


if __name__ == "__main__":
    main()
