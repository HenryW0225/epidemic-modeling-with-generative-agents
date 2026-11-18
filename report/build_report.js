/* The experiment report as a Word file, about five pages. Every number comes from report/facts.json, which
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
const run = (t, o = {}) => new TextRun({ text: t, font: FONT, size: BODY, ...o });
const P = (t, o = {}) => new Paragraph({ children: (Array.isArray(t) ? t : [t]).map(x => typeof x === "string" ? run(x) : run(x.t, x)),
                                         spacing: { after: 110, line: 260 }, ...o });
const H1 = t => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [run(t, { size: 25, bold: true })] });
const LI = t => new Paragraph({ children: [run(t)], numbering: { reference: "bul", level: 0 }, spacing: { after: 70, line: 260 } });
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
                ["xgb", "XGBoost"], ["seir_order", "SEIR with the published effect (18% cut)"]];
const NAME = { agent_order: "the agent model with the order", agent: "the agent model without the order", seir: "SEIR",
               xgb: "XGBoost", seir_order: "SEIR with the published effect" };
const ORD = ["", "", "second", "third", "fourth", "fifth"];
const byError = c => MODELS.map(([k]) => k).sort((a, b) => R(c)[a].pred - R(c)[b].pred);
const rank = c => byError(c).indexOf("agent_order") + 1;
const listAnd = xs => xs.length < 2 ? xs.join("") : `${xs.slice(0, -1).join(", ")} and ${xs[xs.length - 1]}`;
const hc = (c, k) => c.hours[k].change;                                      // % change in hours, fall to Nov 18
const ls = (c, crit, m, f) => c.check_fit_scale[crit][m][f];
const effects = c => [c.order_effect, ...c.check_start.agent.map(a => a.effect), ls(c, "log scale", "agent model", "effect")];
const effAll = BOTH.map(([, c]) => effects(c).map(Math.abs)).flat();
const effLo = Math.floor(Math.min(...effAll)), effHi = Math.ceil(Math.max(...effAll));
const ahead = c => byError(c).slice(0, rank(c) - 1);
const named = (c, ks) => listAnd(ks.map(k => `${NAME[k]} (${n(R(c)[k].pred)})`));
const peakIdx = c => c.dates.indexOf(c.peak.date);
const levelOff = c => { const f = c.forecast.agent_order.slice(c.fit_weeks + 1), m = f.reduce((a, b) => a + b, 0) / f.length;
                        return f.every(v => Math.abs(v / m - 1) < 0.15); };   // level from the first week the order can reach
const highUntilPeak = c => c.real.slice(c.fit_weeks, peakIdx(c) + 1).every(v => v >= 0.6 * c.peak.value);
const halvedAfter = c => { const x = c.real[peakIdx(c) + 1] / c.peak.value; return x > 0.4 && x < 0.6; };
const singleBest = c => c.check_place_split.grid.flat().filter(v => v <= c.check_place_split.best).length === 1;
const D = F.diaries, dS = D.Sanilac, dH = D.Huron, nf = D.no_facts, g = c => c.schedules.base.gate;
const sch = c => c.schedules;
const resampled = n(sch(S).base.resampled + sch(S).pol.resampled + sch(H).base.resampled + sch(H).pol.resampled);
const removed = c => Math.round(c.where_groups.gatherings.change / c.where_total_change * 100);
const share = (c, k) => Math.round(c.where_groups[k].share);
const both = (a, b) => a === b ? `${a}` : `${a} and ${b}`;                    // one number if the counties agree
const WORD = ["no", "one", "two", "three", "four", "five", "six", "seven"];

BOTH.forEach(([nm, c]) => {
  claim(c.fit_weeks === 9 && c.predicted_weeks === 5 && c.runs === 100 && c.runs_started === 100, `${nm}: 9 fitted weeks, 5 forecast, 100 runs kept`);
  claim(c.order_effect < 0 && c.runs_lower === 100, `${nm}: the order lowers infections in every paired run`);
  claim(c.where_groups.gatherings.change < c.where_total_change / 2, `${nm}: most infections prevented are at gatherings and church`);
  claim(levelOff(c), `${nm}: the agent model's infections level off from the first week the order can reach`);
  claim(peakIdx(c) >= c.fit_weeks + 2 && highUntilPeak(c) && halvedAfter(c), `${nm}: real infections stayed high until the peak, then about halved`);
  claim(c.schedules.base.unparsed === 0 && c.schedules.pol.unparsed === 0, `${nm}: every answer readable`);
  claim(c.check_sar.every(r => r.verdict === "inside"), `${nm}: every place's attack rate inside its measured range at the fitted level`);
  claim(singleBest(c), `${nm}: the single multiplier fits best`);
  claim(ls(c, "log scale", "SEIR", "forecast") < ls(c, "log scale", "agent model", "order"), `${nm}: on a log scale SEIR forecasts better`);
  claim(R(c).agent_order.pred < R(c).seir.pred, `${nm}: the agent model with the order forecasts better than SEIR`);
  claim(R(c).seir_order.pred < R(c).agent_order.pred, `${nm}: SEIR with the published effect forecasts better than the agent model`);
  claim(share(c, "gatherings") >= 60 && share(c, "gatherings") <= 72, `${nm}: about two thirds of infections at gatherings and church`);
  claim(share(c, "home") >= 20 && share(c, "home") <= 28, `${nm}: about a quarter of infections at home`);
  claim(c.where_groups.shops.share >= 4 && c.where_groups.shops.share <= 6.5, `${nm}: about 5% of infections in shops`);
});
claim(R(S).xgb.pred < R(S).agent_order.pred && R(H).xgb.pred > R(H).agent_order.pred, "XGBoost beats the agent model in Sanilac only");
claim(hc(S, "out with others") === hc(H, "out with others"), "the same cut in time with others in both counties");
claim(removed(S) === removed(H), "the same share of prevented infections at gatherings in both counties");
claim(BOTH.every(([, c]) => hc(c, "work") < 0 && hc(c, "work") >= -2 && hc(c, "shops and errands") < 0 && hc(c, "shops and errands") >= -5 &&
      hc(c, "work") === hc(S, "work") && hc(c, "shops and errands") === hc(S, "shops and errands")), "work and shops barely changed, alike in both counties");
claim(S.start === H.start, "the same number infected at the start in both counties");
claim(BOTH.every(([, c]) => Math.abs(c.order_effect) >= 30 && Math.abs(c.order_effect) <= 37), "the order cuts infections by about a third");
["with_others_15", "with_others_hours", "shop_any"].forEach(f => ["weekday", "weekend"].forEach(k =>
  claim(dS[k][f][1] === dH[k][f][1], `the diaries are the same for both counties (${k} ${f})`)));

// ---------- title ----------
add(new Paragraph({ children: [run("Epidemiological Generative AI Agent-Based Model", { bold: true, size: 32 })], spacing: { after: 200 } }));

// ---------- 1 ----------
add(H1("1. Summary"));
add(P(`This report describes our county experiment. We built an agent-based model of Sanilac County, Michigan, with one ` +
      `agent for each of its ${n(S.population)} residents, and repeated it for neighbouring Huron County (${n(H.population)} ` +
      `residents). A large language model (LLM) wrote a weekly schedule for every resident twice: once for an ordinary week in ` +
      `fall 2020, and once after reading Michigan's COVID-19 order of November 18, 2020. We fitted the model to the nine weeks ` +
      `of cases before the order, then asked it to forecast the five weeks after.`),
    P(`After reading the order, the agents spent ${whole(hc(S, "out with others"))} less time with people outside their homes. ` +
      `In the model, that cut infections over the next five weeks by about a third: ${whole(S.order_effect)} in Sanilac and ` +
      `${whole(H.order_effect)} in Huron. The size of this effect barely moved under any of our checks, staying between ` +
      `${effLo}% and ${effHi}%.`),
    P("As a forecast, the result is mixed. The agent model did better than SEIR, a standard epidemic model fitted to the same " +
      "data, in both counties. It did worse than SEIR given the published effect of similar orders, and in Sanilac it also " +
      "did worse than XGBoost, a machine-learning forecaster trained on every Michigan county (Table 1). Its main error is " +
      "timing. The agents changed their behaviour the moment the order began, so the model's infections levelled off right " +
      "away. Real infections stayed high for another two to three weeks before falling by half."),
    P("This is a first test with clear limits. We used two counties, both chosen because their cases turned after the order, " +
      "and one LLM answer per person. We have not yet checked the agents' change in behaviour against real movement or " +
      "survey data."));

// ---------- 2 ----------
add(H1("2. Design and data"));
add(P("Michigan's order took effect on November 18, 2020 and was later extended to December 20. It closed indoor dining, " +
      "moved high schools and colleges online, limited home gatherings to 10 people from two households, and closed " +
      "entertainment venues. Stores stayed open at 30% capacity, and schools up to grade 8, churches and work that could " +
      "not be done from home carried on."),
    P("We picked the counties with a screen whose rules we set in advance. A county needed 25,000 to 125,000 residents, one " +
      "statewide order, and cases that rose into the week after the order, peaked one to three weeks later and then fell " +
      "by at least a quarter. Of the 78 counties that passed, 14 were in Michigan. Sanilac had the clearest shape, and its " +
      "neighbour Huron serves as the replication."),
    P(`For cases we used the New York Times county counts, summed into weeks running Wednesday to Tuesday. Reported cases ` +
      `miss many infections, so we divided each week's cases by Michigan's detection rate, which comes from CDC's ` +
      `commercial laboratory serosurvey and ranged from ${Math.round(Math.min(...S.detection) * 100)}% to ` +
      `${Math.round(Math.max(...S.detection) * 100)}% over the period. Every model is scored on these estimated infections. ` +
      `An infection takes about 10 days to appear as a reported case, so the models start on September 6. They are fitted to ` +
      `the nine weeks reported from September 16 to November 17 and forecast the five weeks reported from November 18 to ` +
      `December 22. Two starting values also come from the data: the share of people already immune ` +
      `(${S.immune.toFixed(1)}% in Sanilac, ${H.immune.toFixed(1)}% in Huron) and the number infected at the start ` +
      `(${S.start} in each county). We score each model by its root mean square error (RMSE), the typical size of its ` +
      `weekly error, in infections.`));

// ---------- 3 ----------
const cm = S.people.caution_mix;
add(H1("3. The agent model"));
add(P([{ t: "People. ", bold: true }, `Each resident is one agent. We drew whole households from the American Community ` +
      `Survey's microdata for the three-county area that includes Sanilac and Huron, then reweighted them to match each ` +
      `county's 2020 Census profile: the number of households, the shares of children and of people over 65, households ` +
      `with children, and older people living alone. The drawn populations match these targets within half a percentage ` +
      `point. Each agent keeps the age, sex, job, weekly hours, work start time, commute, school grade, any difficulty ` +
      `running errands, and car access of a real survey record. We added four traits the survey does not have: whether the ` +
      `household goes to church (12% do), whether the person works weekends (so that 35% of workers work on a typical ` +
      `weekend day), how college students took their classes in fall 2020 (46% online, 28% mixed, 26% in person), and how ` +
      `cautious the household was that autumn. Caution comes from Gallup's October 2020 question about contact with people ` +
      `outside the household, weighted by each county's 2020 vote. In Sanilac it ranges from ${pc(cm[0])} of households ` +
      `completely isolated to ${pc(cm[4])} making no attempt to isolate.`]),
    P([{ t: "Schedules. ", bold: true }, `For every resident, the LLM (Qwen3.8-27B, run at temperature 0.9) wrote 14 days: a ` +
      `normal week, a weekday without school for students, and a weekday and a weekend day when the person is mildly ill, ` +
      `sick or recovering. Each day is a list of places and the times the person leaves them, in half-hour steps. The places ` +
      `are home, work, working from home, school, a shop or errand, time with others away from home, and, for care-home ` +
      `residents, inside the facility. The prompt has three parts: a few fixed rules (for example, work at the hours in the ` +
      `person's record, and school on weekdays from about 8 a.m. for seven hours), a description of the person, and the ` +
      `situation. The fall situation describes Michigan's rules that autumn and includes a short paragraph of facts from the ` +
      `2020 American Time Use Survey (ATUS), the diaries in which people recorded where they spent each part of their day. ` +
      `The November 18 version adds a summary of the order and the news that cases were at a record high, and asks how the ` +
      `person's days would change. When an answer could not be read, we asked again with the same prompt; this happened for ` +
      `${resampled} of the 144,036 answers. No schedule was edited.`]),
    P(`The ATUS facts set the overall level of activity. Without them, in a test on 1,000 Sanilac residents, the LLM gave ` +
      `${h2(nf.weekday.with_others_hours[0])} hours a day with others on weekdays, well below the diaries' ` +
      `${h2(nf.weekday.with_others_hours[1])}. With them, the schedules match the diaries closely (Table 2). Because the facts ` +
      `come from those same diaries, this is a check of the calibration rather than an independent validation. Everything ` +
      `else comes from the LLM: how people differ from one another, and how they respond to the order. For example, ` +
      `${both(pc(S.spread.no_outing), pc(H.spread.no_outing))} of adults spend no time with others in their week, while ` +
      `people in households making no attempt to isolate go out on about ${WORD[Math.round(S.spread.days_by_caution[4])]} days a week.`));
add(table(["", "Sanilac", "Huron", "ATUS diaries"], [
  ["Weekdays with time out with others (15 minutes or more)", pc(dS.weekday.with_others_15[0]), pc(dH.weekday.with_others_15[0]), pc(dS.weekday.with_others_15[1])],
  ["Hours a day with others, weekdays / weekends", `${h2(dS.weekday.with_others_hours[0])} / ${h2(dS.weekend.with_others_hours[0])}`,
   `${h2(dH.weekday.with_others_hours[0])} / ${h2(dH.weekend.with_others_hours[0])}`, `${h2(dS.weekday.with_others_hours[1])} / ${h2(dS.weekend.with_others_hours[1])}`],
  ["Days with a shop or errand, weekdays / weekends", `${pc(dS.weekday.shop_any[0])} / ${pc(dS.weekend.shop_any[0])}`,
   `${pc(dH.weekday.shop_any[0])} / ${pc(dH.weekend.shop_any[0])}`, `${pc(dS.weekday.shop_any[1])} / ${pc(dS.weekend.shop_any[1])}`],
  ["Sundays at church", pc(dS.church[0]), pc(dH.church[0]), pc(dS.church[1])],
  ["Weekday work hours vs. each worker's survey hours (correlation)", h2(g(S).corr), h2(g(H).corr), "-"],
], [4560, 1400, 1400, 2000]));
add(CAP("Table 2.", "The fall schedules compared with the ATUS diaries kept in rural areas from September 1 to November 17, " +
        "2020. The schedules cover residents aged 15 and over on days they are well. METHODS.md has the full comparison."));

const SAR = Object.fromEntries(S.check_sar.map(r => [r.place, `${r.measured.toFixed(1)}%`]));
add(table(["Place", "How it is built", "Attack rate"], [
  ["Home", "Survey households; group homes in rooms of two", SAR.home],
  ["Care home", "Institution residents over 65, with nursing staff at 3.8 hours per resident per day", "same as home"],
  ["Work and healthcare", "Employers drawn by size from County Business Patterns, in teams of up to 10; health workers in teams of up to 10", `${SAR.work} and ${SAR.healthcare}`],
  ["School", "The county's public schools by grade (NCES), with classes of 21 up to grade 5 and 27 above; college classes of 27", SAR.school],
  ["Shop", "The county's shops and restaurants, by size; people in a shop are paired every half hour", SAR.shop],
  ["Gatherings and church", "Time with others: groups of seven within 200 neighbourhoods; churchgoers on Sunday mornings, paired", `${SAR.gathering} and ${SAR.church}`],
  ["Car", "Shared rides, by commute mode", SAR.car],
], [1700, 6260, 1400]));
add(CAP("Table 3.", "Where people meet, and the measured secondary attack rate each place's risk is set to (Thompson et al. " +
        "2021; schools: Hershow et al. 2021)."));
add(P([{ t: "Transmission and disease. ", bold: true }, "Every half hour, each person who has not been infected picks up some " +
      "exposure. It equals the place's risk times the average infectiousness of the people they share it with, whether " +
      "that is their household, their group at a gathering, or the one person next to them in a shop. A person's chance of " +
      "being infected that day is 1 − e^(−s × E), where E is the day's total exposure and s is their susceptibility, which " +
      "depends on age (Davies et al. 2020). We set each place's risk so that the model reproduces the measured secondary " +
      "attack rate for that kind of place, the share of people who catch the virus from an infected person they spend time " +
      "with there (Table 3). One multiplier on all of these risks is the only number fitted to the county's cases."]),
    P("The disease follows published values, given here as averages. After a three-day latent period, someone who will " +
      "develop symptoms is infectious for two days before they appear, then mildly ill for two days, sick for four and " +
      "recovering for four, at 30% of full infectiousness while recovering. Someone who never develops symptoms is " +
      "infectious for six days at half strength. Whether a person develops symptoms depends on age. People follow the " +
      "schedule that matches how they feel. Schools meet in person, Labor Day and Thanksgiving use each person's Sunday " +
      "schedule, and from November 18 the order version also sends high school and college students home."));

// ---------- 4 ----------
add(H1("4. Comparison models and fitting"));
add(P(`SEIR is a standard epidemic model. We gave it the agent model's disease timing (three latent days, and an average of ` +
      `${S.infectious_days.toFixed(1)} infectious days in Sanilac and ${H.infectious_days.toFixed(1)} in Huron) and fitted its ` +
      `transmission rate. XGBoost is a machine-learning forecaster. It predicts each of the next five weeks from the last ` +
      `four weeks of cases per 100,000 people, and we trained it on all 83 Michigan counties up to November 17. Its forecasts ` +
      `of cases are turned into infections with the last detection rate known on November 17. Neither model is told about ` +
      `the order. As a reference, we also ran SEIR with its transmission cut by 18% from November 18. That is the published ` +
      `effect of closing businesses such as bars and restaurants (Brauner et al. 2021), and it is how a policy is usually ` +
      `added to a model like SEIR.`),
    P(`SEIR and the agent model each fit one number by least squares on the same nine weeks. SEIR's transmission rate is ` +
      `solved exactly. The agent model is random, so we search for its multiplier on finer and finer grids, ending in steps ` +
      `of 3%, and score each value on the average of 100 runs. The best multipliers are ${S.kappa.toFixed(2)} in Sanilac and ` +
      `${H.kappa.toFixed(2)} in Huron, and at these values every place's attack rate stays inside its measured range. The ` +
      `agent model's forecast is the average of its 100 runs. The runs use the same random seeds with and without the ` +
      `order, so the two versions are identical until November 18.`));

// ---------- 5 ----------
add(H1("5. Results"));
add(table(["", "Sanilac:\nfitted 9 weeks", "Sanilac:\nforecast 5 weeks", "Huron:\nfitted 9 weeks", "Huron:\nforecast 5 weeks"],
          MODELS.map(([k, lab]) => [lab, ...BOTH.map(([, c]) => [R(c)[k].fit == null ? "-" : n(R(c)[k].fit), n(R(c)[k].pred)]).flat()]),
          [3760, 1400, 1400, 1400, 1400]));
add(CAP("Table 1.", "Typical weekly error (RMSE, in infections per week) over the nine fitted weeks and the five forecast " +
        "weeks. The agent model's error is that of the average of its 100 runs. XGBoost is trained on all Michigan counties " +
        "rather than fitted to each county, so it has no fitted-weeks error."));
add(...figure("fig1_forecasts.png", "Figure 1.", "Real infections per week and each forecast. The shaded weeks are the ones " +
              "the models were fitted to. The orange band holds the middle 95% of the agent model's runs with the order."));
const sentence = (nm, c, first) => rank(c) === 1 ? `In ${nm}, ${first ? "the agent model with the order" : "it"} had the lowest error of the five forecasts.`
  : first ? `In ${nm}, the agent model with the order had the ${ORD[rank(c)]} lowest error of the five forecasts ` +
            `(${n(R(c).agent_order.pred)} infections a week), behind ${named(c, ahead(c))}.`
  : `In ${nm} it was ${rank(c) === rank(S) ? "also " : ""}${ORD[rank(c)]} (${n(R(c).agent_order.pred)}), behind ${named(c, ahead(c))}.`;
add(P(`${sentence("Sanilac", S, true)} ${sentence("Huron", H, false)} Figure 1 shows where the error comes from. With the ` +
      `order, the model's infections level off from the week reported November 25, the first week the order could reach. ` +
      `Real infections stayed high until the week reported ${day(S.peak.date)} in Sanilac and ${day(H.peak.date)} in Huron, ` +
      `and only then fell by about half. In short, the agents changed their behaviour at once, while real infections fell ` +
      `two to three weeks later.`),
    P(`The order version had ${whole(S.order_effect)} fewer infections than the version without it in Sanilac and ` +
      `${whole(H.order_effect)} fewer in Huron, and fewer in every one of the 100 paired runs. Almost all of the change came ` +
      `from time with others. The agents cut it by ${whole(hc(S, "out with others"))}, while their time at work and in shops ` +
      `barely moved (down ${whole(hc(S, "work"))} and ${whole(hc(S, "shops and errands"))}). As a result, ${removed(S)}% of the ` +
      `infections the order prevented would have happened at gatherings or church. For comparison, SEIR with the published ` +
      `18% cut lowered infections by ${whole(S.seir_order_effect)} and ${whole(H.seir_order_effect)}. Without the order, about ` +
      `two thirds of the model's infections happen at gatherings and church (${both(share(S, "gatherings") + "%", share(H, "gatherings") + "%")}), ` +
      `about a quarter at home (${both(share(S, "home") + "%", share(H, "home") + "%")}) and only about 5% in shops.`),
    P(`We also checked how much these results depend on our choices, changing one thing at a time (details in METHODS.md). ` +
      `The order's effect stayed between ${effLo}% and ${effHi}% whether the epidemic started with 2 or with 64 infected ` +
      `people, started only among young adults, or was fitted on a log scale. The forecast itself is less stable. It depends ` +
      `strongly on the starting number, and with a log-scale fit SEIR forecast better than the agent model in both counties. ` +
      `Giving homes and other places separate risks did not fit the data better than the single multiplier.`));

// ---------- 6 ----------
add(H1("6. Limitations and next steps"));
[
  "Both counties were chosen because their cases turned after the order. That favours any model that expects a slowdown after November 18, and two counties and one order are not a general test. Next, we plan to run counties chosen without looking at their case curves.",
  "We have not compared the agents' change in behaviour with real movement or survey data from November 2020. This check needs no new schedules and is the most useful next step.",
  "Each person has a single LLM answer, so the spread across runs understates the true uncertainty.",
  "Thanksgiving is treated as an ordinary Sunday, and masks and ventilation are not modelled. Infections are estimated with Michigan's statewide detection rate and a fixed 10-day reporting delay.",
  "Some inputs were published after November 2020, including the 2020 diaries, the 2020 Census and County Business Patterns 2020. None of them contains these counties' cases after November 17.",
].forEach(t => add(LI(t)));

// ---------- 7 ----------
add(H1("7. Reproducing the experiment"));
add(P(`Everything needed to repeat the experiment is in the project repository (epidemic-modeling-with-generative-agents). ` +
      `A single script, run_all.sh, reruns every step in about ${Math.round(F.run.minutes / 60)} hours on a 24-core machine ` +
      `and records checksums of the code and inputs. METHODS.md documents every choice, and PROJECT_HISTORY.md records every ` +
      `earlier version and its results. The schedules were written on two RTX 4090 GPUs, about 15 hours per set. They are ` +
      `stored in the repository, so rerunning the experiment does not need the LLM.`));

add(H1("References"));
[
  "Brauner JM, et al. Inferring the effectiveness of government interventions against COVID-19. Science 2021;371:eabd9338.",
  "Chen T, Guestrin C. XGBoost: a scalable tree boosting system. Proceedings of KDD 2016:785-794.",
  "Davies NG, et al. Age-dependent effects in the transmission and control of COVID-19 epidemics. Nature Medicine 2020;26:1205-1211.",
  "Deville JC, Särndal CE. Calibration estimators in survey sampling. Journal of the American Statistical Association 1992;87:376-382.",
  "Hershow RB, et al. Low SARS-CoV-2 transmission in elementary schools, Salt Lake County, Utah. MMWR 2021;70:442-448.",
  "Lauer SA, et al. The incubation period of coronavirus disease 2019 (COVID-19). Annals of Internal Medicine 2020;172:577-582.",
  "Thompson HA, et al. SARS-CoV-2 setting-specific transmission rates: a systematic review and meta-analysis. Clinical Infectious Diseases 2021;73:e754-e764.",
].forEach(t => add(new Paragraph({ children: [run(t, { size: SMALL })], indent: { left: 300, hanging: 300 }, spacing: { after: 20, line: 230 } })));
add(new Paragraph({ spacing: { before: 60 }, children: [run("Data: New York Times county cases; CDC commercial laboratory " +
      "serosurvey (Bajema et al. 2021); American Community Survey 2015-19 microdata; 2020 Census; BLS American Time Use " +
      "Survey 2020; Gallup Panel, October 19 to November 1, 2020; Michigan 2020 presidential vote; County Business Patterns " +
      "2020; NCES Common Core of Data 2019-20; IPEDS Fall Enrollment 2020; CMS Payroll-Based Journal; Michigan's order of " +
      "November 15, 2020. Further disease references are in METHODS.md.", { size: SMALL })] }));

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
