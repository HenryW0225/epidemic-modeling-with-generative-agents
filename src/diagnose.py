"""A look inside the agent model: where infections happen, who gets infected, how much
time people spend in each setting and with how many others, and the risk per hour.

Re-runs the fitted model (parameters from run_experiment.npz) with the same seeds as the main
run, so these are the same runs.

    COUNTY=sanilac python3 src/diagnose.py      -> counties/sanilac/results/diagnose.{txt,npz,png}
"""
import datetime as dt, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import county, run_experiment as X, sim, locations as L

SETTINGS = L.PLACES

def _one(args):
    kappa, seeds, immune, seed, arm = args
    dz = sim.Disease(kappa=kappa, seeds=seeds, initial_immune=immune, risk=X.G["risk"])
    kw = dict(sched_after=X.G["pol"], switch_day=X.SWITCH) if arm == "policy" else {}
    r = sim.simulate(X.G["pop"], X.G["base"], dz, X.SIM_START, X.DAYS,
                     rng=np.random.default_rng(seed), record_where=True, outside=X.G["outside"], **kw)
    return r["infected_day"].astype(np.int16), r["infected_where"]

def roles(pop, loc):
    """One role per person, first match wins (places of one draw, locations.assign)."""
    age = pop["age"]; emp = np.asarray(pop["employed"], bool); lives = pop["lives"]
    pt = loc["place_type"]; wt = np.where(loc["work"] >= 0, pt[np.maximum(loc["work"], 0)], -1)
    in_class = loc["school"] >= 0
    rules = [("nursing-home resident", (lives == "institution") & (pop["place_facility"] == "nursing")),
             ("other institution resident", lives == "institution"), ("group-home resident", lives == "dorm"),
             ("student", in_class), ("works from home", emp & (pop["commute"] == "works from home")),
             ("care-home staff", emp & (wt == L.CARE)), ("healthcare worker", emp & (wt == L.HEALTH)),
             ("store, restaurant or recreation staff", loc["staff_of"] >= 0), ("education worker", emp & (wt == L.SCHOOL)),
             ("other worker", emp), ("under 5", age < 5), ("65+, not working", age >= 65),
             ("adult, not working", np.ones(len(age), bool))]
    out = np.full(len(age), -1)
    for i, (_, m) in enumerate(rules):
        out[(out < 0) & m] = i
    return [n for n, _ in rules], out

def exposure(pop, world, sched):
    """Hours per person per day in each setting (fine health state, averaged over the window's real calendar), and how
    many other simulated people are there with you."""
    n = len(pop["age"]); rows = np.arange(n)
    student = np.asarray(pop["student"], bool)
    rng = np.random.default_rng(1)
    K = len(L.PLACES); blocks = np.zeros(K); others = np.zeros(K); pb = np.zeros(K)
    for t in range(X.DAYS):
        date = X.SIM_START + dt.timedelta(t); healthy, _ = sim.day_slots(date, student)
        day = sched[rows, healthy].astype(np.int64); ctx = world.day(day, rng)
        for b in range(sim.BLOCKS):
            here = world.place_now(day[:, b], ctx); typ = world.ptype[here]
            cnt = np.bincount(here)
            blocks += np.bincount(typ, minlength=K)
            others += np.bincount(typ, cnt[here] - 1.0, K); pb += np.bincount(typ, minlength=K)
    hours = blocks * 0.5 / X.DAYS / n
    return hours, others / np.maximum(pb, 1)

# the schedule letters (generate.LETTERS) of the places people go out to
OUT_PLACES = ("work", "school", "stores and errands", "doctor", "eating out", "visits", "gatherings", "church",
              "recreation")
OUT_LETTERS = ((sim.W,), (sim.SC,), (sim.C,), (sim.M,), (sim.F,), (sim.V,), (sim.G,), (sim.PR,), (sim.EX,))

def hours_out(pop, base, pol):
    """Average hours per day (a 7-day week of healthy days) at work, school, shops and errands, and
    out with others, fall 2020 vs Nov 18, as the model uses them: after the order, high-school and
    college students live their no-school weekday (sim.order_remote). Care-home residents left out."""
    keep = pop["lives"] != "institution"; remote = sim.order_remote(pop)[keep]
    out = {}
    for tag, sched in (("fall", base), ("nov18", pol)):
        s = np.asarray(sched[keep]); week = s[:, :7].copy()             # healthy Monday to Sunday
        if tag == "nov18": week[remote, :5] = s[remote, sim.NOSCHOOL][:, None, :]
        out[tag] = np.array([np.isin(week, lt).sum((1, 2)).mean() * 0.5 / 7 for lt in OUT_LETTERS])
    return out

def plot(npz_path, png_path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = np.load(npz_path); S = list(d["settings"]); keep = [i for i, s in enumerate(S) if s != "car"]   # car ~0%
    INK, MUTE, CB, CP = "#1a1a1a", "#8a8a8a", "#3b6ea5", "#e08a1e"
    plt.rcParams.update({"figure.dpi": 170, "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#cccccc"})
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[1, 1.25, 1]))
    inf = d["weekly_by_setting_base"].sum(0); y = np.arange(len(keep))[::-1]
    ax[0].barh(y + 0.2, d["hours"][keep] / d["hours"].sum() * 100, 0.4, color="#c9c9c9", label="share of time")
    ax[0].barh(y - 0.2, inf[keep] / inf.sum() * 100, 0.4, color=CB, label="share of infections")
    ax[0].set_yticks(y); ax[0].set_yticklabels([S[i] for i in keep]); ax[0].set_xlabel("%")
    ax[0].legend(frameon=False, loc="lower right"); ax[0].set_title("Where time goes vs where infections happen", loc="left", fontsize=11)
    names = list(d["role_names"]); att = [d["attack_base"][d["role"] == i].mean() * 100 for i in range(len(names))]
    o = np.argsort(att); ax[1].barh(np.arange(len(names)), np.array(att)[o], color=CB)
    ax[1].set_yticks(np.arange(len(names))); ax[1].set_yticklabels(np.array(names)[o])
    for i, v in enumerate(np.array(att)[o]): ax[1].text(v + 0.8, i, f"{v:.0f}%", va="center", fontsize=8.5, color=INK)
    end = X.SIM_START + dt.timedelta(X.DAYS - 1); F = X.FIT                # the predicted weeks
    ax[1].set_xlabel(f"% infected, {X.SIM_START:%b %d} - {end:%b %d} (no change)"); ax[1].set_title("Who gets infected", loc="left", fontsize=11)
    diff = d["weekly_by_setting_pol"][F:].sum(0) - d["weekly_by_setting_base"][F:].sum(0)
    ax[2].barh(y, diff[keep], color=[CP if v < 0 else MUTE for v in diff[keep]])
    ax[2].axvline(0, color=INK, lw=.8); ax[2].set_yticks(y); ax[2].set_yticklabels([S[i] for i in keep])
    ax[2].set_xlabel(f"change in infections reported {X.D['dates'][F]:%b %d} - {X.data.END:%b %d} (average run)")
    ax[2].set_title(f"What the Nov 18 schedules changed (net {diff.sum():+.0f})", loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig(png_path, bbox_inches="tight"); print("->", png_path)

if __name__ == "__main__":
    out = str(county.RESULTS / "diagnose")
    r = np.load(county.MAIN)
    assert np.allclose(r["risk"], sim.risk_values()), "risk values differ from run_experiment.npz"
    par = (float(r["kappa"]), int(r["seeds"]), float(r["immune"]))
    with Pool(X.WORKERS, initializer=X._init) as pool:
        seeds_run = [int(x) for x in r["run_seeds"]]              # the main run's kept runs
        nrun = len(seeds_run)
        runs = {arm: pool.map(_one, [(*par, s, arm) for s in seeds_run]) for arm in ("baseline", "policy")}
    X._init()
    pop = X.G["pop"]; n = len(pop["age"]); world = sim.World(pop, np.random.default_rng(0)); loc = world.loc
    names, role = roles(pop, loc)
    lines = []; say = lambda s="": (print(s), lines.append(s))
    say(f"Agent model, {nrun} runs per version (the main run's runs, same seeds). "
        f"kappa {par[0]}, start {par[1]}")
    say("risk per day together, before kappa: " + ", ".join(f"{p} {v:g}" for p, v in zip(L.PLACES, r["risk"])))

    # 1. where infections happen, by week
    wk = {}
    for arm, rr in runs.items():
        m = np.zeros((X.NW, len(SETTINGS)))
        for day, where in rr:
            ok = (day >= 0) & (where >= 0)
            np.add.at(m, (day[ok] // 7, where[ok]), 1)
        wk[arm] = m / nrun
    assert np.allclose(wk["baseline"].sum(1), r["base"].mean(0)) and np.allclose(wk["policy"].sum(1), r["pol"].mean(0)), \
        "not the main run's runs"
    say("\n1. WHERE PEOPLE ARE INFECTED (share of infections in the window)")
    say(f"   {'':12s}" + "".join(f"{s:>11s}" for s in SETTINGS))
    for arm in wk:
        tot = wk[arm].sum(0); say(f"   {arm:12s}" + "".join(f"{x / tot.sum():>11.1%}" for x in tot))
    say("   by week reported, no change (infections per week):")
    for w in range(X.NW):
        say(f"   {str(X.D['dates'][w])[5:]:>12s}" + "".join(f"{x:>11.0f}" for x in wk["baseline"][w]))
    d = wk["policy"][X.FIT:].sum(0) - wk["baseline"][X.FIT:].sum(0)
    say(f"   Nov 18 schedules minus no change, the {X.NW - X.FIT} predicted weeks:" + "".join(f" {s} {x:+.0f}" for s, x in zip(SETTINGS, d)))

    # 2. who gets infected
    say("\n2. WHO GETS INFECTED (share of the group infected in the window)")
    say(f"   {'':22s}{'people':>8s}{'no change':>11s}{'Nov 18':>9s}   where (no change)")
    att = {arm: np.mean([(day >= 0) for day, _ in rr], 0) for arm, rr in runs.items()}
    for i, nm in enumerate(names):
        g = role == i
        wh = np.zeros(len(SETTINGS))
        for day, where in runs["baseline"]:
            ok = g & (where >= 0); wh += np.bincount(where[ok], minlength=len(SETTINGS))
        top = ", ".join(f"{SETTINGS[j]} {wh[j]/max(wh.sum(),1):.0%}" for j in np.argsort(-wh)[:3] if wh[j] > 0)
        say(f"   {nm:22s}{g.sum():>8,}{att['baseline'][g].mean():>11.1%}{att['policy'][g].mean():>9.1%}   {top}")
    age = pop["age"]
    for lo, hi in ((0, 4), (5, 17), (18, 24), (25, 44), (45, 64), (65, 79), (80, 120)):
        g = (age >= lo) & (age <= hi)
        say(f"   {f'age {lo}-{hi}':22s}{g.sum():>8,}{att['baseline'][g].mean():>11.1%}{att['policy'][g].mean():>9.1%}")
    ch = np.asarray(pop["church"], bool)
    for nm, g in (("churchgoers", ch), ("not churchgoers", ~ch)):
        say(f"   {nm:22s}{g.sum():>8,}{att['baseline'][g].mean():>11.1%}{att['policy'][g].mean():>9.1%}")
    hs = np.bincount(pop["hid"].astype(int))[pop["hid"].astype(int)]; home = pop["lives"] == "home"
    for lo, hi in ((1, 1), (2, 2), (3, 4), (5, 99)):
        g = home & (hs >= lo) & (hs <= hi)
        say(f"   {f'household of {lo}' + (f'-{hi}' if hi != lo else ''):22s}{g.sum():>8,}"
            f"{att['baseline'][g].mean():>11.1%}{att['policy'][g].mean():>9.1%}")

    # 3. time, crowding and risk per hour
    hours, crowd = exposure(pop, world, X.G["base"])
    inf_per = wk["baseline"].sum(0)
    say("\n3. TIME, CROWDING AND RISK (no change, fine health state, real calendar)")
    say(f"   {'':11s}{'hours/day':>10s}{'share of time':>15s}{'share of infections':>21s}"
        f"{'others there':>14s}{'infections per 10k person-hours':>34s}")
    for j, s in enumerate(SETTINGS):
        ph = hours[j] * n * X.DAYS
        say(f"   {s:11s}{hours[j]:>10.2f}{hours[j]/hours.sum():>15.1%}{inf_per[j]/inf_per.sum():>21.1%}"
            f"{crowd[j]:>14.1f}{(inf_per[j] / ph * 1e4 if ph else 0):>34.2f}")

    ho = hours_out(pop, X.G["base"], X.G["pol"])
    say("\n4. WHAT THE AI AGENTS CHANGED (hours per day, healthy residents, average day of the week)")
    say(f"   {'':20s}{'fall 2020':>11s}{'Nov 18':>9s}{'change':>9s}")
    for j, s in enumerate(OUT_PLACES):
        say(f"   {s:20s}{ho['fall'][j]:>11.2f}{ho['nov18'][j]:>9.2f}" + (f"{ho['nov18'][j] / ho['fall'][j] - 1:>+9.0%}" if ho['fall'][j] else "      -"))

    Path(out + ".txt").write_text("\n".join(lines) + "\n")
    np.savez(out + ".npz", weekly_by_setting_base=wk["baseline"], weekly_by_setting_pol=wk["policy"],
             hours_fall=ho["fall"], hours_nov18=ho["nov18"], hours_places=np.array(OUT_PLACES),
             attack_base=att["baseline"], attack_pol=att["policy"], role=role, role_names=np.array(names),
             hours=hours, crowd=crowd, settings=np.array(SETTINGS), target=r["target"], dates=r["dates"])
    print(f"-> {out}.txt, {out}.npz")
    plot(out + ".npz", out + ".png")
