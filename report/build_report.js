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
                ["xgb", "XGBoost"], ["seir_order", "SEIR told the order (18% cut)"]];
const NAME = { agent_order: "our model with the order", agent: "our model without the order", seir: "SEIR",
               xgb: "XGBoost", seir_order: "SEIR told the order" };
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
const startRange = c => { const r = c.check_start.agent.filter(x => x.name.startsWith("start "));
                          return [Math.min(...r.map(x => x.start)), Math.max(...r.map(x => x.start))]; };
const errRange = (c, k) => { const r = k === "seir" ? c.check_start.seir : c.check_start.agent;
                             const v = r.filter(x => x.name.startsWith("start ")).map(x => k === "seir" ? x.forecast : x.order);
                             return `${n(Math.min(...v))} to ${n(Math.max(...v))}`; };
const effects = BOTH.map(([, c]) => [c.order_effect, ...c.check_start.agent.map(r => r.effect),
                                     ...Object.values(c.check_fit_scale).map(x => x["agent model"].effect),
                                     ...["seeds100", "draw2"].filter(k => st(c, k)).map(k => st(c, k).order_effect)]).flat().map(Math.abs);
const atPeak = c => { const k = c.dates.indexOf(c.peak.date); return MODELS.map(([m]) => c.forecast[m][k]); };

// ---------- the claims behind the text ----------
BOTH.forEach(([nm, c]) => {
  const k = c.dates.indexOf(c.peak.date), o = c.forecast.agent_order, F0 = c.fit_weeks, pre = F0 + c.weeks_before_order;
  claim(c.fit_weeks === 7 && c.predicted_weeks === 7 && c.runs_started === 100, `${nm}: 7 fitted weeks, 7 forecast, 100 runs`);
  claim(sets(c).length === 4 && sets(c).every(k => sch(c)[k].unparsed === 0), `${nm}: four sets, every answer readable`);
  claim(k >= F0 && Math.max(...atPeak(c)) < 0.5 * c.peak.value, `${nm}: at the real peak every forecast is under half of it`);
  claim(c.real[c.real.length - 1] < 0.55 * c.peak.value, `${nm}: real infections about halved after the peak`);
  claim(c.real.slice(0, 5).every(v => v < 100), `${nm}: the first five fitted weeks nearly flat`);
  claim(MODELS.every(([m]) => c.forecast[m].slice(F0, k + 1).every((v, i) => v < c.real[F0 + i])),
        `${nm}: every model below the real infections in every forecast week up to the peak`);
  claim(o.slice(k).every((v, i, a) => i === 0 || v > a[i - 1]), `${nm}: our model with the order still rising after the peak week`);
  claim(o.slice(pre).every((v, i) => v < c.forecast.agent[pre + i]), `${nm}: with the order below without it once the order reaches cases`);
  claim(R(c).agent.before === R(c).agent_order.before, `${nm}: the two versions identical before the order`);
  claim(R(c).agent_order.pred < R(c).xgb.pred, `${nm}: better than XGBoost`);
  claim(Math.abs(R(c).agent_order.pred / R(c).seir.pred - 1) < 0.15, `${nm}: within 15% of SEIR`);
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
claim(pairs.length === 14 && lost.length === 1 && lost[0].nm === "Sanilac" && lost[0].start === S.start,
      "started the same way, our model with the order beats SEIR in all but Sanilac's main run");
claim(R(S).agent_order.pred > R(S).seir.pred && R(H).agent_order.pred < R(H).seir.pred, "worse than SEIR in Sanilac, better in Huron");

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
      `and ${n(H.peak.value)} in Huron, and no forecast reached half of that. Our model was about as accurate as SEIR ` +
      `(better in Huron, worse in Sanilac), better than XGBoost, and steadier: started from the same number of ` +
      `infections, it beat SEIR in ${pairs.length - lost.length} of ${pairs.length} tests. After reading the order, the ` +
      `simulated people cut back on visits, gatherings and eating out, which lowered infections by ${whole(S.order_effect)} ` +
      `in Sanilac and ${whole(H.order_effect)} in Huron. These results held with new random runs and with a second set of ` +
      `LLM-written days.`),
    P(`Every model missed for the same main reason: behaviour in the model is the same from September to November, and ` +
      `the fitted weeks were mostly flat. The next step is to have the LLM write a separate week for each month, so ` +
      `the model can follow how people's days changed as fall went on.`));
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
      "live the day that matches how they feel. One number, a multiplier on " +
      `every place's risk, is fitted to the county's cases: ${S.kappa.toFixed(2)} in Sanilac and ${H.kappa.toFixed(2)} ` +
      `in Huron.`]));

// ---------- 4 ----------
add(H1("4. The comparison"));
add(P(`SEIR is the standard epidemic model: one transmission rate, fitted to the same seven weeks, with our model's ` +
      `disease timing. XGBoost is a machine-learning forecaster (Chen and Guestrin 2016), trained on the weekly cases of ` +
      `all 83 Michigan counties. ` +
      `Neither knows about the order. As a reference we also ran SEIR told the order: its transmission cut by 18% from ` +
      `November 18, the published effect of closing businesses such as bars and restaurants (Brauner et al. 2021). Our ` +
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
      `no forecast reached half of them (at most ${n(Math.max(...atPeak(S)))} and ${n(Math.max(...atPeak(H)))}). The models ` +
      `were fitted to seven weeks, the first five of them nearly flat, and every one stayed below the real infections up ` +
      `to the peak.`]),
    P([{ t: "Our model against the others. ", bold: true }, `Over the seven forecast weeks, our model with the order came ` +
      `${ORD[rank(S)]} of the five in Sanilac (${n(R(S).agent_order.pred)}, against SEIR's ${n(R(S).seir.pred)}) and ` +
      `${ORD[rank(H)]} in Huron (${n(R(H).agent_order.pred)}, against SEIR's ${n(R(H).seir.pred)}); XGBoost came last in ` +
      `both. In the three weeks before the order could show up, our model's error was ${n(R(S).agent.before)} and ` +
      `${n(R(H).agent.before)}, against SEIR's ${n(R(S).seir.before)} and ${n(R(H).seir.before)}. Our model also fitted ` +
      `the seven weeks slightly better than SEIR in both counties.`]),
    P([{ t: "Steadier than SEIR. ", bold: true }, `The forecast depends strongly on how many people are infected at the ` +
      `start, which seven weeks of cases cannot pin down. Started from the same number, from ${startRange(S)[0]} to ` +
      `${startRange(S)[1]} infections, our model with the order beat SEIR in ${pairs.length - lost.length} of the ` +
      `${pairs.length} tests in the two counties; the exception is Sanilac's main run. With fewer starting infections ` +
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
add(P([{ t: "Checks. ", bold: true }, `The results held with 100 new runs (other starting infections and other contacts) ` +
      `and with the second set of LLM-written days: across them and every check, the order lowered infections by ` +
      `${Math.round(Math.min(...effects))}% to ${Math.round(Math.max(...effects))}%. To match the cases, the fitted ` +
      `multiplier raises every place's risk by about ${whole(kappa * 100 - 100)}, which puts the attack rates at home ` +
      `(${sar(S, "home")} in Sanilac) and at gatherings (${sar(S, "gathering")}) above their measured ranges.`]));

// ---------- 6 ----------
add(H1("6. Limitations and next steps"));
[
  [{ t: "Behaviour is fixed from September to November. ", bold: true }, "The fall schedules describe one typical week, so the model cannot speed up as cases did from late October; nor can SEIR, with one fitted rate. Next: a separate week for each month, written by the LLM."],
  [{ t: "The starting number matters. ", bold: true }, `Starting from ${startRange(S)[0]} to ${startRange(S)[1]} infections instead of the data's ${S.start}, our model's error ranges from ${errRange(S, "agent")} in Sanilac (SEIR: ${errRange(S, "seir")}).`],
  [{ t: "More outings than the diaries. ", bold: true }, "The prompt's diary facts set the level of activity, but the LLM overshot it. Next: state the total in the prompt and check every prompt against the diaries."],
  [{ t: "Two counties, one order. ", bold: true }, "Both counties were chosen because their cases turned after the order. Next: counties chosen without looking at their curves, and a check of the simulated response against real movement data from November 2020."],
  [{ t: "Simplifications. ", bold: true }, "People we do not simulate (such as coworkers from other counties) are as infectious as the county's own; restaurants count as casual contact like stores; masks and ventilation are not modelled; infections are estimated with Michigan's statewide detection rate."],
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
