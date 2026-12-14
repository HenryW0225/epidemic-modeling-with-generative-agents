/* The experiment report as a Word file, about six pages. Every number comes from report/facts.json, which
   report/facts.py reads from the result and schedule files; METHODS.md has every detail this report leaves out. A
   sentence that states something about the results is checked against them (claim), so the build stops if the
   results no longer say it.
       python3 report/facts.py && node report/build_report.js      -> report/Epidemiological_Generative_AI_Agent_Based_Model.docx
   Needs the docx package (npm install docx). */
const fs = require("fs"), path = require("path");
const { Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell, WidthType, ShadingType,
        BorderStyle, AlignmentType, ImageRun, Footer, PageNumber, LevelFormat } = require("docx");

const HERE = __dirname, ROOT = process.env.FACTS_ROOT || path.join(HERE, "..");
const F = JSON.parse(fs.readFileSync(path.join(ROOT, "report", "facts.json"), "utf8"));
const S = F.Sanilac, H = F.Huron, BOTH = [["Sanilac", S], ["Huron", H]];

// ---------- formatting ----------
const FONT = "Arial", BODY = 20, SMALL = 17;                  // half-points: 10 pt text, 8.5 pt tables and captions
const n = x => Math.round(x).toLocaleString("en-US");
const pc = (x, d = 0) => `${(x * 100).toFixed(d)}%`;          // a share from 0 to 1
const whole = x => `${Math.round(Math.abs(x))}%`;             // a percentage, as a whole number
const h2 = x => x.toFixed(2);
const day = s => new Date(s + "T12:00:00Z").toLocaleDateString("en-US", { month: "long", day: "numeric", timeZone: "UTC" });
const prevDay = s => new Date(Date.parse(s + "T12:00:00Z") - 864e5).toISOString().slice(0, 10);
const run = (t, o = {}) => new TextRun({ text: t, font: FONT, size: BODY, ...o });
const P = (t, o = {}) => new Paragraph({ children: (Array.isArray(t) ? t : [t]).map(x => typeof x === "string" ? run(x) : run(x.t, x)),
                                         spacing: { after: 110, line: 260 }, ...o });
const H1 = t => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [run(t, { size: 25, bold: true })] });
const LI = t => new Paragraph({ children: (Array.isArray(t) ? t : [t]).map(x => typeof x === "string" ? run(x) : run(x.t, x)),
                                numbering: { reference: "bul", level: 0 }, spacing: { after: 70, line: 260 } });
const CAP = (label, t) => new Paragraph({ children: [run(label + " ", { bold: true, size: SMALL }), run(t, { size: SMALL })],
                                         spacing: { before: 40, after: 160 } });
function table(header, rows, widths) {
  const line = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
  const cell = (t, w, head, bold) => new TableCell({ width: { size: w, type: WidthType.DXA },
    shading: head ? { type: ShadingType.CLEAR, fill: "EDEDED", color: "auto" } : undefined,
    margins: { top: 30, bottom: 30, left: 80, right: 80 },
    children: String(t).split("\n").map(x => new Paragraph({ children: [run(x, { size: SMALL, bold: head || bold })], spacing: { after: 0 } })) });
  return new Table({ width: { size: widths.reduce((a, b) => a + b, 0), type: WidthType.DXA }, columnWidths: widths,
    borders: { top: line, bottom: line, left: line, right: line, insideHorizontal: line, insideVertical: line },
    rows: [new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, widths[i], true)) }),
           ...rows.map(r => new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, widths[i], false, i === 0)) }))] });
}
function figure(file, label, caption, px = 624) {
  const buf = fs.readFileSync(path.join(ROOT, "results", file));
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  return [new Paragraph({ children: [new ImageRun({ type: "png", data: buf, transformation: { width: px, height: Math.round(px * h / w) },
           altText: { title: label, description: caption, name: file } })], alignment: AlignmentType.CENTER,
           spacing: { before: 80, after: 40 }, keepNext: true }), CAP(label, caption)];
}
// a sentence written by hand states something about the results: stop the build if the results no longer say it
const claim = (ok, what) => { if (ok) return; if (process.env.REPORT_DRAFT) console.warn("DRAFT, does not hold: " + what);   // REPORT_DRAFT: test builds only
                              else throw new Error("the report text no longer matches the results: " + what); };
const kids = []; const add = (...xs) => xs.flat().forEach(x => kids.push(x));

// ---------- numbers used in the text ----------
const R = c => c.rmse;
const MODELS = [["agent_order", "Agent model, with the order"], ["agent", "Agent model, without the order"], ["seir", "SEIR"],
                ["xgb", "XGBoost"], ["seir_order", "SEIR told the order (18% cut)"],
                ["seir_outside", "SEIR with infections from outside"], ["seir_outside_order", "The same, told the order"]];
const NAME = { agent_order: "our model with the order", agent: "our model without the order", seir: "SEIR",
               xgb: "XGBoost", seir_order: "SEIR told the order", seir_outside: "SEIR with infections from outside",
               seir_outside_order: "SEIR with infections from outside, told the order" };
const ORD = ["", "first", "second", "third", "fourth", "fifth"];
const byError = c => MODELS.map(([k]) => k).sort((a, b) => R(c)[a].pred - R(c)[b].pred);
const rank = c => byError(c).indexOf("agent_order") + 1;
const listAnd = xs => xs.length < 2 ? xs.join("") : `${xs.slice(0, -1).join(", ")} and ${xs[xs.length - 1]}`;
const hc = (c, k) => c.hours[k].change;                                      // % change in hours, fall to Nov 18
const D = F.diaries, dS = D.Sanilac, dH = D.Huron, g = c => c.schedules.base.gate;
const sch = c => c.schedules;
const sets = c => ["base", "pol", "base_d2", "pol_d2"].filter(k => sch(c)[k]);
const asked = BOTH.map(([, c]) => sets(c).map(k => sch(c)[k].resampled)).flat().reduce((a, b) => a + b, 0);
const answers = BOTH.map(([, c]) => sets(c).length * c.population).reduce((a, b) => a + b, 0);
const share = (c, k) => Math.round(c.where_groups[k].share);
const removed = c => Math.round(c.where_groups["visits and gatherings"].change / c.where_total_change * 100);
const st = (c, k) => c.stability[k];
const sar = (c, p) => pc(c.check_sar.find(x => x.place === p).fitted / 100, 0);
const kappa = (S.kappa + H.kappa) / 2;
// the check of the number infected at the start: our model with the order against SEIR started the same way
const pairs = BOTH.map(([nm, c]) => c.check_start.agent.filter(r => !r.name.startsWith("young"))
  .map(r => ({ nm, start: r.start, agent: r.order, seir: c.check_start.seir.find(s => s.start === r.start).forecast }))).flat();
const lost = pairs.filter(p => p.agent >= p.seir);
const fitStart = c => { const best = r => r.reduce((x, y) => y.fit < x.fit ? y : x);   // the start each model fits best
                        return { agent: best(c.check_start.agent), seir: best(c.check_start.seir) }; };
const startRange = c => { const r = c.check_start.agent.filter(x => x.name.startsWith("start "));
                          return [Math.min(...r.map(x => x.start)), Math.max(...r.map(x => x.start))]; };
const errRange = (c, k) => { const r = k === "seir" ? c.check_start.seir : c.check_start.agent;
                             const v = r.filter(x => x.name.startsWith("start ")).map(x => k === "seir" ? x.forecast : x.order);
                             return `${n(Math.min(...v))} to ${n(Math.max(...v))}`; };
const effects = BOTH.map(([, c]) => [c.order_effect, ...c.check_start.agent.map(r => r.effect),
                                     ...Object.values(c.check_fit_scale).map(x => x["agent model"].effect),
                                     ...["seeds100", "draw2"].filter(k => st(c, k)).map(k => st(c, k).order_effect)]).flat().map(Math.abs);
const atPeak = c => { const k = c.dates.indexOf(c.peak.date); return MODELS.map(([m]) => c.forecast[m][k]); };
// the two added checks: version 1's test (fitted to the 9 weeks up to the order), and transmission that follows the season
const OT = c => c.old_test.rmse, SE = c => c.season.rmse;
const V2 = c => c.nooutside.rmse, V2OT = c => c.nooutside_old_test.rmse;   // version 2: no infections from outside
const SEIRS = ["seir", "seir_order", "seir_outside", "seir_outside_order"];
const SO = c => c.season_old_test ? c.season_old_test.rmse : null;      // remade by run_all.sh (lost with the box on Nov 21)
const so = (c, k) => SO(c) ? n(SO(c)[k].pred) : "(not run)";

// ---------- the claims behind the text ----------
BOTH.forEach(([nm, c]) => {
  const k = c.dates.indexOf(c.peak.date), o = c.forecast.agent_order, F0 = c.fit_weeks, pre = F0 + c.weeks_before_order;
  claim(c.fit_weeks === 7 && c.predicted_weeks === 7 && c.runs_started === 100, `${nm}: 7 fitted weeks, 7 forecast, 100 runs`);
  claim(sets(c).length === 4 && sets(c).every(k => sch(c)[k].unparsed === 0), `${nm}: four sets, every answer readable`);
  claim(k >= F0 && Math.max(...atPeak(c)) < 0.55 * c.peak.value, `${nm}: at the real peak every forecast at most about half of it`);
  claim(c.real[c.real.length - 1] < 0.55 * c.peak.value, `${nm}: real infections about halved after the peak`);
  claim(c.real.slice(0, 5).every(v => v < 100), `${nm}: the first five fitted weeks nearly flat`);
  claim(MODELS.every(([m]) => c.forecast[m].slice(F0, k + 1).every((v, i) => v < c.real[F0 + i])),
        `${nm}: every model below the real infections in every forecast week up to the peak`);
  claim(o.slice(k).every((v, i, a) => i === 0 || v > a[i - 1]), `${nm}: our model with the order still rising after the peak week`);
  claim(o.slice(pre).every((v, i) => v < c.forecast.agent[pre + i]), `${nm}: with the order below without it once the order reaches cases`);
  claim(R(c).agent.before === R(c).agent_order.before, `${nm}: the two versions identical before the order`);
  claim(R(c).agent_order.pred < R(c).xgb.pred, `${nm}: better than XGBoost`);
  claim(SEIRS.every(k => R(c).agent_order.pred < R(c)[k].pred), `${nm}: better than every SEIR`);
  claim(R(c).xgb.pred === Math.max(...MODELS.map(([k]) => R(c)[k].pred)), `${nm}: XGBoost last`);
  claim(R(c).agent_order.pred < V2(c).agent_order.pred && OT(c).agent_order.pred < V2OT(c).agent_order.pred,
        `${nm}: the infections from outside lowered our model's error on both tests`);
  claim(Math.abs(R(c).agent_order.fit - V2(c).agent_order.fit) <= 3 && Math.abs(OT(c).agent_order.fit - V2OT(c).agent_order.fit) <= 3,
        `${nm}: the infections from outside barely changed the fit`);
  claim(OT(c).agent_order.pred < OT(c).seir_outside.pred, `${nm}: the old test, better than SEIR with the same infections from outside`);
  claim(c.outside.county_rise > 2 * c.outside.state_rise, `${nm}: the county's cases rose more than twice as fast as the state's`);
  claim(R(c).agent_order.before < R(c).seir.before, `${nm}: before the order reaches cases, lower error than SEIR`);
  claim(R(c).agent_order.fit <= R(c).seir.fit, `${nm}: fits the seven weeks at least as well as SEIR`);
  claim(R(c).agent_order.pred > R(c).agent.pred, `${nm}: with the order scored worse than without it`);
  claim(["gatherings", "eating out", "recreation"].every(k => hc(c, k) < -33) && hc(c, "visits") <= -12 && hc(c, "visits") >= -22,
        `${nm}: gatherings, eating out and recreation down by more than a third, visits by about a sixth`);
  claim(c.check_sar.every(x => (["home", "gathering"].includes(x.place) ? "above" : "inside") === x.verdict),
        `${nm}: home and gathering attack rates above their measured ranges, every other place inside`);
  claim(Math.abs(c.kappa - kappa) < 0.1, `${nm}: the two multipliers close`);
  claim(["seeds100", "draw2"].every(k => st(c, k) && Math.abs(st(c, k).rmse.agent_order.pred / R(c).agent_order.pred - 1) < 0.15 &&
                                          Math.abs(st(c, k).order_effect - c.order_effect) < 5),
        `${nm}: the stability runs within 15% of the error and 5 points of the effect`);
  claim(["eating out", "visits", "gatherings", "recreation"].every(k => hc(c, k) < 0) &&
        ["work", "stores and errands"].every(k => Math.abs(hc(c, k)) <= 10), `${nm}: outings down, work and stores within 10%`);
  const d = D[nm]; claim(d.weekday.with_others_15[0] > d.weekday.with_others_15[1] + 0.1, `${nm}: more weekdays with others than the diaries`);
  claim(Math.abs(d.church[0] - d.church[1]) <= 0.02, `${nm}: church as in the diaries`);
  claim(removed(c) > 50, `${nm}: most of the infections the order removed were at visits and gatherings`);
});
claim(S.weeks_before_order === 3 && H.weeks_before_order === 3 && S.first_order_week === H.first_order_week, "three weeks before the order");
claim(pairs.length === 14 && lost.length === 2 && lost[0].nm === "Sanilac" && lost[1].nm === "Huron" &&
      lost.every(p => p.start !== S.start && p.start !== H.start),
      "started the same way, our model with the order beats SEIR in 12 of 14 tests, the main runs among them");
claim(BOTH.every(([, c]) => c.old_test.fit_weeks === 9 && c.old_test.predicted_weeks === 5 && OT(c).agent_order.pred < OT(c).seir.pred),
      "the old test: 9 fitted weeks, 5 forecast; our model with the order beat SEIR in both counties");
claim(OT(H).agent_order.pred === Math.min(...MODELS.map(([k]) => OT(H)[k].pred)) && OT(S).xgb.pred < OT(S).agent_order.pred,
      "the old test: our model with the order best of all in Huron, XGBoost better in Sanilac");
claim(MODELS.filter(([k]) => OT(S)[k].pred < OT(S).agent_order.pred).map(([k]) => k).sort().join() === "seir_order,seir_outside_order,xgb",
      "the old test, Sanilac: behind exactly XGBoost and the two SEIRs told the order");
claim(BOTH.every(([, c]) => st(c, "seeds100").rmse.agent_order.pred > R(c).seir.pred &&
                            st(c, "seeds100").rmse.agent_order.pred < 1.1 * R(c).seir.pred && st(c, "draw2").rmse.agent_order.pred < R(c).seir.pred),
      "with 100 new runs slightly behind SEIR in both counties, with the second draw ahead");
claim(BOTH.every(([, c]) => SE(c).agent_order.fit < R(c).agent_order.fit && SE(c).agent_order.pred < R(c).agent_order.pred),
      "the season: a better fit and a better forecast in both counties");
claim(BOTH.every(([, c]) => SO(c) && MODELS.filter(([k]) => k !== "xgb").every(([k]) => SO(c)[k].pred > 1.5 * OT(c)[k].pred)),
      "the season on the old test: every model's error at least 1.5 times as large");
claim(F.season.lower === 42.1, "the season's published strength");
claim(BOTH.every(([, c]) => c.check_place_split.best === R(c).agent_order.fit), "separate risks for homes never fit better than one multiplier");
claim(BOTH.every(([, c]) => { const a = c.check_start.agent, b = a.reduce((x, y) => y.fit < x.fit ? y : x);
                              const q = c.check_start.seir, e = q.reduce((x, y) => y.fit < x.fit ? y : x);
                              return b.start === 2 && b.order < R(c).agent_order.pred && e.start === 2 && e.forecast > 4 * R(c).seir.pred; }),
      "fitting the starting number would pick 2 for both models: a better forecast for ours, a far worse one for SEIR");
claim(D.by_month.every((m, i, a) => i === 0 || m.days_with_others < a[i - 1].days_with_others), "diaries: days with others fell month by month to the order");

// ---------- title ----------
add(new Paragraph({ children: [run("Epidemiological Generative AI Agent-Based Model", { bold: true, size: 32 })], spacing: { after: 60 } }));
add(new Paragraph({ children: [run("Forecasting a COVID-19 wave and a state order in two Michigan counties", { size: 22, color: "52514E" })],
                    spacing: { after: 200 } }));

// ---------- 1 ----------
add(H1("1. Summary"));
add(P(`We built a model of Sanilac County, Michigan, with one simulated person for each of its ${n(S.population)} ` +
      `residents, and repeated it for neighbouring Huron County (${n(H.population)} residents). Each person lives in real ` +
      `places taken from government data, and a large language model (LLM) wrote their days: once for fall 2020, and ` +
      `once after reading Michigan's COVID-19 order of November 18, 2020 (Figure 1). We fitted the model to seven weeks ` +
      `of cases, September 16 to November 3, and asked it to forecast the next seven weeks, against two standard ` +
      `methods, SEIR and XGBoost.`),
    P(`Every method missed the size of the November wave: real infections rose to ${n(S.peak.value)} a week in Sanilac ` +
      `and ${n(H.peak.value)} in Huron, and no forecast reached more than about half of that. Our model was more accurate ` +
      `than XGBoost in both counties and about as accurate as SEIR: better in the main run (${n(R(S).agent_order.pred)} ` +
      `and ${n(R(H).agent_order.pred)}, against SEIR's ${n(R(S).seir.pred)} and ${n(R(H).seir.pred)}), slightly worse ` +
      `with 100 new random runs (${n(st(S, "seeds100").rmse.agent_order.pred)} and ` +
      `${n(st(H, "seeds100").rmse.agent_order.pred)}). It was steadier: started from the same number of ` +
      `infections, it beat SEIR in ${pairs.length - lost.length} of ${pairs.length} tests. After reading the order, the ` +
      `simulated people cut back on visits, gatherings and eating out, which lowered infections by ${whole(S.order_effect)} ` +
      `in Sanilac and ${whole(H.order_effect)} in Huron, and this held with new random runs and with a second set of ` +
      `LLM-written days.`),
    P(`Every model missed for the same reasons: the fitted weeks were flat for five weeks and then rose fast, and ` +
      `none caught the fall in December. In our model, the people residents meet from outside the county are as ` +
      `infectious as Michigan's people at the time; this lowered its forecast error but not its fit error, because ` +
      `cases rose ${Math.round(S.outside.county_rise)}-fold in Sanilac and ${Math.round(H.outside.county_rise)}-fold in ` +
      `Huron in the three weeks before the forecast, and only ${Math.round(S.outside.state_rise)}-fold in Michigan. Fitted instead to the nine weeks up to the order (the ` +
      `test of our first version), our model with the order beat SEIR in both counties. Fitting the number infected at ` +
      `the start as well would pick ${fitStart(S).agent.start} for both models in both counties, which improves our model's forecast ` +
      `(${n(fitStart(S).agent.order)} and ${n(fitStart(H).agent.order)}) but makes SEIR's far worse ` +
      `(${n(fitStart(S).seir.forecast)} and ${n(fitStart(H).seir.forecast)}); both keep the number the data give. ` +
      `Separate risks for homes did not fit better, and letting transmission follow the season improved the forecast ` +
      `on one test and made it far worse on the other, so the model stays as it was.`));
add(...figure("fig1_model.png", "Figure 1.", "How the model works."));

// ---------- 2 ----------
add(H1("2. The test"));
add(P("Michigan's order took effect on November 18, 2020, and was later extended to December 20. It closed indoor dining, " +
      "moved high schools and colleges online and limited home gatherings to two households. Stores stayed open with " +
      "limits, and schools up to grade 8, churches and work that could not be done from home carried on."),
    P("We chose the counties with rules set before looking at them: 25,000 to 125,000 residents, one statewide order, and " +
      "cases that rose into the order and fell afterwards. Sanilac had the clearest shape of the 14 Michigan counties that " +
      "passed; its neighbour Huron is the replication."),
    P(`Cases come from the New York Times, in weeks running Wednesday to Tuesday. Many infections were never reported, so ` +
      `each week's cases are divided by Michigan's detection rate from CDC's serosurvey (${Math.round(Math.min(...S.detection) * 100)}% ` +
      `to ${Math.round(Math.max(...S.detection) * 100)}%), and every model is scored on these estimated infections. An ` +
      `infection takes about 10 days to be reported, so the order can first change the cases reported in the week of ` +
      `November 25: the first three forecast weeks test the fall behaviour alone. Each model's score is its root mean ` +
      `square error (RMSE), the typical size of its weekly error, in infections.`));

// ---------- 3 ----------
const cm = S.people.caution_mix;
add(H1("3. The model"));
add(P([{ t: "People. ", bold: true }, `Each simulated person is a real census survey record (American Community Survey) of ` +
      `the three-county area, weighted so each county matches its 2020 Census profile. A record gives age, household, job, ` +
      `work hours and commute, school, car and income. Four traits come from other surveys: church attendance, weekend ` +
      `work, how college students took classes in fall 2020, and each household's caution that autumn (Gallup, by the ` +
      `county's 2020 vote: in Sanilac, from ${pc(cm[0])} completely isolated to ${pc(cm[4])} not isolating at all).`]),
    P([{ t: "Places. ", bold: true }, `Every place comes from government data (Table 1): homes in 2020 Census blocks, jobs ` +
      `where people from each neighbourhood actually work (${pc(S.people.works_outside / S.people.workers)} of Sanilac's ` +
      `workers work outside the county), the schools of each district, and the county's stores, restaurants and clinics. ` +
      `Only who meets whom is drawn at random, anew in every run.`]));
add(table(["Place", "How it is built", "Data"], [
  ["Home", "Each household in an occupied home of a Census block; care homes, jails and group homes in the county's real facilities", "2020 Census"],
  ["Work", "A job in a block where people from the same neighbourhood and industry work, within the person's commute time; teams of up to 10", "LODES 2019"],
  ["School", "The district's school for the child's grade; classes of 21 or 27, with the school's teachers", "NCES 2019-20"],
  ["Stores, restaurants, clinics, recreation", "The county's blocks with those jobs; each household picks one a day, a bigger and nearer one more likely", "LODES 2019"],
  ["Visits and gatherings", "Groups of about 15 friends and relatives, mostly living nearby", "Sutcliffe et al. 2012"],
  ["Church", "Congregations of about 70 in each ZIP code area", "National Congregations Study"],
], [2300, 5260, 1800]));
add(CAP("Table 1.", "Where the simulated people meet."));
add(P([{ t: "Days written by an LLM. ", bold: true }, `For every person, an open-weight LLM (Qwen3.8-27B) wrote 15 days: a week ` +
      `when well, Thanksgiving, a school day off, and days when mildly ill, sick or recovering. Each day lists where the ` +
      `person is, from 12 kinds of place, in half-hour steps. The prompt gives three things and no rules about behaviour: ` +
      `the answer's format; the situation (facts from fall 2020 time-use diaries, then the state's rules in force); and ` +
      `the person, described from their record and real places. The November 18 version says the rules changed that day ` +
      `and lists the order. No schedule was edited: the ${pc(asked / answers, 0)} of answers that could not be read ` +
      `(${n(asked)} of ${n(answers)}) were simply asked again. Every set was written twice with different random seeds.`]),
    P(`The schedules match the diaries for church, but have more time out with other people: ` +
      `${pc(dS.weekday.with_others_15[0])} of weekdays in Sanilac and ${pc(dH.weekday.with_others_15[0])} in Huron, against ` +
      `${pc(dS.weekday.with_others_15[1])} in the diaries (Table 2). The LLM matched the kinds of outing the facts give ` +
      `numbers for and added gatherings and recreation on top.`));
add(table(["", "Sanilac", "Huron", "Diaries"], [
  ["Weekdays with time out with others", pc(dS.weekday.with_others_15[0]), pc(dH.weekday.with_others_15[0]), pc(dS.weekday.with_others_15[1])],
  ["Hours a day with others, weekday / weekend", `${h2(dS.weekday.with_others_hours[0])} / ${h2(dS.weekend.with_others_hours[0])}`,
   `${h2(dH.weekday.with_others_hours[0])} / ${h2(dH.weekend.with_others_hours[0])}`, `${h2(dS.weekday.with_others_hours[1])} / ${h2(dS.weekend.with_others_hours[1])}`],
  ["Weekdays with a store or errand", pc(dS.weekday.shop_any[0]), pc(dH.weekday.shop_any[0]), pc(dS.weekday.shop_any[1])],
  ["Sundays at church", pc(dS.church[0]), pc(dH.church[0]), pc(dS.church[1])],
], [4560, 1400, 1400, 2000]));
add(CAP("Table 2.", `The fall schedules against the 2020 time-use diaries of people in rural areas, ` +
        `${day(D.window[0].slice(0, 4) + "-" + D.window[0].slice(4, 6) + "-" + D.window[0].slice(6))} to ` +
        `${day(D.window[1].slice(0, 4) + "-" + D.window[1].slice(4, 6) + "-" + D.window[1].slice(6))}, 2020; residents ` +
        `aged 15 and over, on days they are well.`));
add(P([{ t: "Infection. ", bold: true }, "Every half hour, people who share a place can infect each other, more so the " +
      "longer they are together and the more infectious the others are. Each kind of place has its own risk, set so the " +
      "model reproduces that place's measured attack rate (the share of contacts who catch it: Thompson et al. 2021). " +
      "The disease follows published timings, with children less susceptible than adults (Davies et al. 2020); people " +
      "live the day that matches how they feel. The people residents meet whom we do not simulate (coworkers from " +
      "other counties, classmates at college, other riders, nursing staff from elsewhere) are as infectious as " +
      "Michigan's people at the time: the state's cases divided by the same detection rate, held at the last week " +
      "reported before a forecast, so a forecast uses nothing a forecaster would not have had. One number, a multiplier on " +
      `every place's risk, is fitted to the county's cases: ${S.kappa.toFixed(2)} in Sanilac and ${H.kappa.toFixed(2)} ` +
      `in Huron.`]));

// ---------- 4 ----------
add(H1("4. The comparison"));
add(P(`SEIR is the standard epidemic model: one transmission rate, fitted to the same seven weeks, with our model's ` +
      `disease timing. XGBoost is a machine-learning forecaster (Chen and Guestrin 2016), trained on the weekly cases of ` +
      `all 83 Michigan counties. ` +
      `Neither knows about the order. As a reference we also ran SEIR told the order: its transmission cut by 18% from ` +
      `November 18, the published effect of closing businesses such as bars and restaurants (Brauner et al. 2021), and ` +
      `SEIR with the same infections from outside as our model: ${pc(S.outside.eps)} of each resident's contact in ` +
      `Sanilac and ${pc(H.outside.eps)} in Huron (from our model's places) is with people as infectious as Michigan's. Our ` +
      `model runs 100 times, with and without the order (the same random seeds, so the two are identical until November 18), ` +
      `and its forecast is the average.`));

// ---------- 5 ----------
add(H1("5. Results"));
add(...figure("fig2_forecasts.png", "Figure 2.", "Real infections per week and each forecast. Shaded grey: the weeks the " +
              "models were fitted to; dotted line: the order. The orange band holds the middle 95% of our model's runs with " +
              "the order."));
add(table(["", "Sanilac:\nfitted weeks", "Sanilac:\nforecast", "Huron:\nfitted weeks", "Huron:\nforecast"],
          MODELS.map(([k, lab]) => [lab, ...BOTH.map(([, c]) => [R(c)[k].fit == null ? "-" : n(R(c)[k].fit), n(R(c)[k].pred)]).flat()]),
          [3760, 1400, 1400, 1400, 1400]));
add(CAP("Table 3.", "Typical weekly error (RMSE, infections per week; lower is better) over the seven fitted weeks and the " +
        "seven forecast weeks. XGBoost is trained on all Michigan counties, so it has no fitted-weeks error."));
add(P([{ t: "Every model missed the wave. ", bold: true }, `Real infections rose to ${n(S.peak.value)} a week in Sanilac ` +
      `(reported ${day(S.peak.date)}) and ${n(H.peak.value)} in Huron (${day(H.peak.date)}), then about halved. In those weeks ` +
      `no forecast reached more than about half of them (at most ${n(Math.max(...atPeak(S)))} and ${n(Math.max(...atPeak(H)))}). The models ` +
      `were fitted to seven weeks, the first five of them nearly flat, and every one stayed below the real infections up ` +
      `to the peak.`]),
    P([{ t: "Our model against the others. ", bold: true }, `Over the seven forecast weeks, our model with the order ` +
      `scored ${n(R(S).agent_order.pred)} in Sanilac and ${n(R(H).agent_order.pred)} in Huron, better than SEIR ` +
      `(${n(R(S).seir.pred)} and ${n(R(H).seir.pred)}), SEIR with the same infections from outside ` +
      `(${n(R(S).seir_outside.pred)} and ${n(R(H).seir_outside.pred)}) and either SEIR told the order; XGBoost came ` +
      `last in both. The margin over SEIR is within our model's own randomness: with 100 new runs it scored ` +
      `${n(st(S, "seeds100").rmse.agent_order.pred)} and ${n(st(H, "seeds100").rmse.agent_order.pred)}, slightly ` +
      `behind SEIR, and with the second set of LLM-written days ${n(st(S, "draw2").rmse.agent_order.pred)} and ` +
      `${n(st(H, "draw2").rmse.agent_order.pred)}. In the three weeks before the order could show up, our model's error was ${n(R(S).agent.before)} and ` +
      `${n(R(H).agent.before)}, against SEIR's ${n(R(S).seir.before)} and ${n(R(H).seir.before)}. Our model fitted ` +
      `the seven weeks about as well as SEIR (${n(R(S).agent_order.fit)} and ${n(R(H).agent_order.fit)}, against ` +
      `${n(R(S).seir.fit)} and ${n(R(H).seir.fit)}).`]),
    P([{ t: "Steadier than SEIR. ", bold: true }, `The forecast depends strongly on how many people are infected at the ` +
      `start, which seven weeks of cases cannot pin down. Started from the same number, from ${startRange(S)[0]} to ` +
      `${startRange(S)[1]} infections, our model with the order beat SEIR in ${pairs.length - lost.length} of the ` +
      `${pairs.length} tests in the two counties; the exceptions are Sanilac started from ${lost[0].start} ` +
      `(${n(lost[0].agent)} against SEIR's ${n(lost[0].seir)}) and Huron from ${lost[1].start} (${n(lost[1].agent)} ` +
      `against ${n(lost[1].seir)}). With fewer starting infections ` +
      `SEIR's error grows far faster (Sanilac, 8 infections: ` +
      `${n(pairs.find(p => p.nm === "Sanilac" && p.start === 8).seir)} against ${n(pairs.find(p => p.nm === "Sanilac" && p.start === 8).agent)}).`]),
    P([{ t: "The order. ", bold: true }, `After reading the order, the simulated people cut gatherings, eating out and ` +
      `recreation by more than a third and visits by about a sixth, while their time at work and in stores barely changed ` +
      `(Figure 3). This lowered infections over the forecast by ${whole(S.order_effect)} in Sanilac and ` +
      `${whole(H.order_effect)} in Huron (SEIR told the order: ${whole(S.seir_order_effect)} and ${whole(H.seir_order_effect)}); ` +
      `${removed(S)}% and ${removed(H)}% of the infections it removed were at visits and gatherings. Since every forecast ` +
      `was already too low, the version with the order scored worse than the one without it. Its infections grow more ` +
      `slowly after the order but keep rising through December, while the real ones halved.`]));
add(...figure("fig3_order.png", "Figure 3.", "Left: where our model's infections happen, without the order. Right: how the " +
              "simulated people's hours in each kind of place changed after they read the order."));
add(P([{ t: "Checks. ", bold: true }, `The order's effect held with 100 new runs (other starting infections and other ` +
      `contacts) and with the second set of LLM-written days: across them and every check, it lowered infections by ` +
      `${Math.round(Math.min(...effects))}% to ${Math.round(Math.max(...effects))}%. To match the cases, the fitted ` +
      `multiplier raises every place's risk by about ${whole(kappa * 100 - 100)}, which puts the attack rates at home ` +
      `(${sar(S, "home")} in Sanilac) and at gatherings (${sar(S, "gathering")}) above their measured ranges.`]),
    P([{ t: "The test of our first version. ", bold: true }, `Fitted to the nine weeks up to the order and forecasting the ` +
      `five weeks after it, every model sees the start of the wave. There our model with the order scored ` +
      `${n(OT(S).agent_order.pred)} in Sanilac and ${n(OT(H).agent_order.pred)} in Huron, against SEIR's ` +
      `${n(OT(S).seir.pred)} and ${n(OT(H).seir.pred)}, SEIR told the order's ${n(OT(S).seir_order.pred)} and ` +
      `${n(OT(H).seir_order.pred)}, and XGBoost's ${n(OT(S).xgb.pred)} and ${n(OT(H).xgb.pred)}: the best of all ` +
      `in Huron, behind XGBoost and SEIR told the order (${n(OT(S).seir_order.pred)}, or ` +
      `${n(OT(S).seir_outside_order.pred)} with the infections from outside) in Sanilac.`]),
    P([{ t: "Infections from outside the county. ", bold: true }, `We added them after the review of our second ` +
      `version, in which the people we do not simulate were as infectious as the county's own. They lowered our ` +
      `model's error with the order on both tests: from ${n(V2(S).agent_order.pred)} to ${n(R(S).agent_order.pred)} in ` +
      `Sanilac and from ${n(V2(H).agent_order.pred)} to ${n(R(H).agent_order.pred)} in Huron on the main test, and from ` +
      `${n(V2OT(S).agent_order.pred)} to ${n(OT(S).agent_order.pred)} and from ${n(V2OT(H).agent_order.pred)} to ` +
      `${n(OT(H).agent_order.pred)} on the test of our first version. The fit barely changed. Our model with them ` +
      `beat SEIR given the same infections on both tests in both counties.`]),
    P([{ t: "The season, tried and not kept. ", bold: true }, `COVID-19 spreads more easily in winter: across 143 ` +
      `European regions, transmission was ${F.season.lower.toFixed(0)}% lower at its summer low than at its January ` +
      `peak (Gavenčiak et al. 2022). With that curve in our model and in SEIR, nothing fitted, both fit the seven weeks ` +
      `better (our model: ${n(SE(S).agent_order.fit)} and ${n(SE(H).agent_order.fit)}, against ${n(R(S).agent_order.fit)} ` +
      `and ${n(R(H).agent_order.fit)}), and our model's forecast improves in both counties (${n(SE(S).agent_order.pred)} ` +
      `against ${n(R(S).agent_order.pred)} and ${n(SE(H).agent_order.pred)} against ${n(R(H).agent_order.pred)}). But on the test of our ` +
      `first version every model overshoots December far more (our model with the order: ${so(S, "agent_order")} and ` +
      `${so(H, "agent_order")}), because the season keeps raising transmission while real infections fell. It helps ` +
      `only the test it was tried on, so we did not keep it.`]));

// ---------- 6 ----------
add(H1("6. Limitations and next steps"));
[
  [{ t: "The fast rise of late October. ", bold: true }, `From the week of ${day(S.outside.rise_from)} to the week of ${day(S.outside.rise_to)}, cases rose ${Math.round(S.outside.county_rise)}-fold in Sanilac and ${Math.round(H.outside.county_rise)}-fold in Huron but only ${Math.round(S.outside.state_rise)}-fold in Michigan, so infections from outside cannot explain it, and no model with one fitted number follows it.`],
  [{ t: "Behaviour is fixed from September to November. ", bold: true }, `The fall schedules describe one typical week. The 2020 diaries show no rise in contact to add: the share of days with time with others away from home fell from ${pc(D.by_month[0].days_with_others)} in September to ${pc(D.by_month[1].days_with_others)} in October and ${pc(D.by_month[2].days_with_others)} in the first half of November.`],
  [{ t: "The end of the wave. ", bold: true }, "No model caught the fall in December; in our model behaviour changes only with the order."],
  [{ t: "The starting number matters. ", bold: true }, `Starting from ${startRange(S)[0]} to ${startRange(S)[1]} infections instead of the data's ${S.start}, our model's error ranges from ${errRange(S, "agent")} in Sanilac (SEIR: ${errRange(S, "seir")}).`],
  [{ t: "More outings than the diaries. ", bold: true }, "The prompt's diary facts set the level of activity, but the LLM overshot it. Next: state the total in the prompt and check every prompt against the diaries."],
  [{ t: "Two counties, one order. ", bold: true }, "Both counties were chosen because their cases turned after the order. Next: counties chosen without looking at their curves, and a check of the simulated response against real movement data from November 2020."],
  [{ t: "Simplifications. ", bold: true }, "People we do not simulate are as infectious as Michigan's average, and during a forecast stay at the last week reported before it; restaurants count as casual contact like stores; masks and ventilation are not modelled; infections are estimated with Michigan's statewide detection rate."],
].forEach(t => add(LI(t)));

// ---------- 7 ----------
add(H1("7. Reproducing it"));
add(P(`Everything is in the project repository (epidemic-modeling-with-generative-agents): the code, the government ` +
      `data with its sources, and the LLM's schedules, so rerunning the experiment does not need the LLM. One script, ` +
      `run_all.sh, reruns every step and records checksums of the code and inputs. METHODS.md describes every choice; ` +
      `PROJECT_HISTORY.md records every version and result, including an early run in which restaurants caused half of ` +
      `all infections (they now count as casual contact, like stores).`));

add(H1("References"));
[
  "Brauner JM, et al. Inferring the effectiveness of government interventions against COVID-19. Science 2021;371:eabd9338.",
  "Chaves M, et al. Congregations in 21st century America. National Congregations Study, Duke University, 2021.",
  "Chen T, Guestrin C. XGBoost: a scalable tree boosting system. Proceedings of KDD 2016:785-794.",
  "Davies NG, et al. Age-dependent effects in the transmission and control of COVID-19 epidemics. Nature Medicine 2020;26:1205-1211.",
  "Gavenčiak T, et al. Seasonal variation in SARS-CoV-2 transmission in temperate climates: a Bayesian modelling study in 143 European regions. PLoS Computational Biology 2022;18:e1010435.",
  "Sutcliffe A, et al. Relationships and the social brain: integrating psychological and evolutionary perspectives. British Journal of Psychology 2012;103:149-168.",
  "Thompson HA, et al. SARS-CoV-2 setting-specific transmission rates: a systematic review and meta-analysis. Clinical Infectious Diseases 2021;73:e754-e764.",
].forEach(t => add(new Paragraph({ children: [run(t, { size: SMALL })], indent: { left: 300, hanging: 300 }, spacing: { after: 20, line: 230 } })));
add(new Paragraph({ spacing: { before: 60 }, children: [run("Data: New York Times county cases; CDC commercial laboratory " +
      "serosurvey; American Community Survey 2015-19 microdata; 2020 Census; LEHD Origin-Destination Employment Statistics " +
      "(LODES) 2019; NCES school data 2019-20; American Time Use Survey 2020; Gallup Panel, fall 2020. Every source and " +
      "reference is in METHODS.md.", { size: SMALL })] }));

// ---------- document ----------
const doc = new Document({
  creator: "build_report.js", title: "Epidemiological Generative AI Agent-Based Model",
  styles: { default: { document: { run: { font: FONT, size: BODY } },
                       heading1: { run: { font: FONT, size: 25, bold: true, color: "000000" },
                                   paragraph: { spacing: { before: 220, after: 90 }, keepNext: true, keepLines: true } } } },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
                                                       style: { paragraph: { indent: { left: 360, hanging: 260 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 16, color: "7F7F7F" })] })] }) },
    children: kids }],
});
const OUTFILE = "Epidemiological_Generative_AI_Agent_Based_Model.docx";
const OUT = process.env.REPORT_OUT || path.join(HERE, OUTFILE);
Packer.toBuffer(doc).then(buf => { fs.writeFileSync(OUT, buf); console.log(`-> ${OUT}`); });
