"""Build each county's real places from 2020 government data: counties/<county>/data/places.json.

Run once; the raw files stay outside the repository (their sources and md5 sums are written into places.json).
    python3 src/prepare_places.py RAW_DIR          (RAW_DIR holds the downloads listed in SOURCES)

    blocks       every 2020 Census block of the county: where it is, its residents, occupied homes and group
                 quarters by kind (2020 Census redistricting data, P.L. 94-171), its town, township, ZIP code and
                 school district (LODES 2020 block crosswalk)
    jobs         where the county's residents work: for each home block group, the work blocks of their jobs and
                 how many, by industry group (LODES origin-destination, all jobs, both ends in Michigan)
    work_blocks  each of those work blocks: where it is, its town and county, and its jobs by industry
                 (LODES workplace area characteristics, which also locate the county's stores, restaurants,
                 clinics and recreation)
LODES is for 2019, on 2020 Census blocks (LODES version 8): its jobs are those held in April, and April 2020 was the
spring lockdown (stores and restaurants closed), so 2019 is closer to how the county worked in autumn 2020 (decided
2026-11-18, before any result).
    schools      the public schools of every district that serves the county (NCES Common Core of Data 2019-20)
                 and the county's private schools (NCES Private School Survey 2019-20)
Nothing here is estimated or fitted: every number is copied from these files.
"""
import csv, gzip, hashlib, io, json, re, sys, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COUNTIES = {"sanilac": ("26151", "SANILAC"), "huron": ("26063", "HURON")}
SOURCES = {
    "pl/mi2020.pl.zip": "https://www2.census.gov/programs-surveys/decennial/2020/data/01-Redistricting_File--PL_94-171/Michigan/mi2020.pl.zip",
    "lodes/mi_od_main_JT00_2019.csv.gz": "https://lehd.ces.census.gov/data/lodes/LODES8/mi/od/mi_od_main_JT00_2019.csv.gz",
    "lodes/mi_wac_S000_JT00_2019.csv.gz": "https://lehd.ces.census.gov/data/lodes/LODES8/mi/wac/mi_wac_S000_JT00_2019.csv.gz",
    "lodes/mi_xwalk.csv.gz": "https://lehd.ces.census.gov/data/lodes/LODES8/mi/mi_xwalk.csv.gz",
    "nces/ccd_dir_2019_mi.json": "https://educationdata.urban.org/api/v1/schools/ccd/directory/2019/?fips=26",
    "pss/pss1920_pu_csv.zip": "https://nces.ed.gov/surveys/pss/zip/pss1920_pu_csv.zip",
}
# LODES workplace sectors (NAICS) used for the places people visit; the rest are workplaces only
CNS = {f"CNS{k:02d}": v for k, v in enumerate(
    ["agriculture", "mining", "utilities", "construction", "manufacturing", "wholesale", "retail", "transportation",
     "information", "finance", "real estate", "professional services", "management", "administrative services",
     "education", "health care and social assistance", "arts, entertainment and recreation",
     "accommodation and food services", "other services", "public administration"], start=1)}

def school_name(name):
    """The education data portal drops punctuation from school names ("CroswellLexington High School", "Marlette JrSr
    High School", "Caseville School K12"): put back the hyphens."""
    return re.sub(r"K12\b", "K-12", re.sub(r"(?<=[a-z])(?=[A-Z])", "-", name))

def pss_grade(code):
    """PSS grade codes (2019-20): 1 ungraded, 2 prekindergarten, 3 kindergarten, 4 transitional kindergarten,
    5 transitional first grade, 6-17 grades 1-12 -> -1 pre-K, 0 kindergarten, 1-12."""
    c = int(code)
    return {1: 0, 2: -1, 3: 0, 4: 0, 5: 1}.get(c, c - 5)

def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()

def census_blocks(raw, fips):
    """P.L. 94-171: residents (POP100), occupied homes (H1 2) and group quarters by kind (P5) per block."""
    z = zipfile.ZipFile(raw / "pl/mi2020.pl.zip")
    geo = {}
    with z.open("migeo2020.pl") as f:
        for line in io.TextIOWrapper(f, encoding="latin-1"):
            x = line.rstrip("\n").split("|")
            if x[2] == "750" and x[9].startswith(fips):                     # summary level 750 = block
                geo[x[7]] = dict(id=x[9], pop=int(x[-7]), lat=float(x[-5]), lon=float(x[-4]))
    with z.open("mi000022020.pl") as f:
        for line in io.TextIOWrapper(f, encoding="latin-1"):
            x = line.rstrip("\n").split("|")
            if x[4] in geo: geo[x[4]]["occupied"] = int(x[150])               # H0010002: occupied housing units
    kinds = ["correctional", "juvenile", "nursing", "other_inst", "noninst", "college", "military", "other_noninst"]
    with z.open("mi000032020.pl") as f:
        for line in io.TextIOWrapper(f, encoding="latin-1"):
            x = line.rstrip("\n").split("|")
            if x[4] in geo:                                                  # P0050003-P0050010, skipping 2 (all institutional)
                for k, v in zip(kinds, x[7:15]): geo[x[4]]["gq_" + k] = int(v)
    return {b["id"]: b for b in geo.values()}

def crosswalk(raw, keep):
    out = {}
    with gzip.open(raw / "lodes/mi_xwalk.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            if keep(r):
                out[r["tabblk2020"]] = dict(county=r["cty"], county_name=r["ctyname"].replace(", MI", ""),
                                            bg=r["bgrp"], zcta=r["zcta"], place=r["stplcname"].replace(", MI", ""),
                                            township=r["ctycsubname"].split(" (")[0], district=r["stschool"],
                                            lat=float(r["blklatdd"]), lon=float(r["blklondd"]))
    return out

def main(raw):
    raw = Path(raw)
    sources = {k: dict(url=u, md5=md5(raw / k)) for k, u in SOURCES.items()}
    xw_all = crosswalk(raw, lambda r: True)
    ccd = json.load(open(raw / "nces/ccd_dir_2019_mi.json"))["results"]
    pss = list(csv.DictReader(io.TextIOWrapper(zipfile.ZipFile(raw / "pss/pss1920_pu_csv.zip").open("pss1920_pu.csv"),
                                               encoding="latin-1")))
    wac = {}
    with gzip.open(raw / "lodes/mi_wac_S000_JT00_2019.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            wac[r["w_geocode"]] = {k: int(r[k]) for k in ["C000"] + list(CNS)}
    for name, (fips, upper) in COUNTIES.items():
        blocks = census_blocks(raw, fips)
        for b, v in blocks.items():
            x = xw_all[b]
            v.update({k: x[k] for k in ("bg", "zcta", "place", "township", "district")})
        # where the county's residents work: home block group -> work block, by LODES industry group
        jobs = {}
        with gzip.open(raw / "lodes/mi_od_main_JT00_2019.csv.gz", "rt") as f:
            for r in csv.DictReader(f):
                if r["h_geocode"].startswith(fips):
                    bg = r["h_geocode"][:12]
                    d = jobs.setdefault(bg, {}).setdefault(r["w_geocode"], [0, 0, 0])
                    for k, col in enumerate(("SI01", "SI02", "SI03")): d[k] += int(r[col])
        wb = sorted({w for d in jobs.values() for w in d} | {b for b in wac if b.startswith(fips)})
        work_blocks = {w: dict(county=xw_all[w]["county"], county_name=xw_all[w]["county_name"],
                               place=xw_all[w]["place"], township=xw_all[w]["township"], zcta=xw_all[w]["zcta"],
                               lat=xw_all[w]["lat"], lon=xw_all[w]["lon"], jobs=wac.get(w, {"C000": 0}))
                       for w in wb}
        districts = {v["district"] for v in blocks.values() if v["pop"] > 0}
        schools = [dict(id=s["ncessch"], name=school_name(s["school_name"]), district=s["leaid"], district_name=s["lea_name"],
                        lat=s["latitude"], lon=s["longitude"], lo=s["lowest_grade_offered"], hi=s["highest_grade_offered"],
                        enrollment=s["enrollment"], type=s["school_type"], county=str(s["county_code"]), public=True)
                   for s in ccd if s["leaid"] in districts and s["school_status"] in (1, 3, 4, 5, 8)
                   and (s["enrollment"] or 0) > 0 and s["lowest_grade_offered"] is not None]
        for s in pss:
            if s["PSTABB"] == "MI" and s["PCNTNM"].upper() == upper and int(s["NUMSTUDS"] or 0) > 0:
                schools.append(dict(id="pss" + s["PPIN"], name=s["PINST"].title().replace("'S", "'s"),
                                    district=None, district_name=None, lat=float(s["LATITUDE20"]),
                                    lon=float(s["LONGITUDE20"]), lo=pss_grade(s["LOGR2020"]), hi=pss_grade(s["HIGR2020"]),
                                    enrollment=int(s["NUMSTUDS"]), type=1, county=fips, public=False))
        out = dict(county=name, fips=fips, sources=sources, sectors=CNS, blocks=blocks, jobs=jobs,
                   work_blocks=work_blocks, schools=schools)
        dest = ROOT / "counties" / name / "data" / "places.json"
        dest.write_text(json.dumps(out, separators=(",", ":")))
        pop = sum(v["pop"] for v in blocks.values()); occ = sum(v["occupied"] for v in blocks.values())
        gq = {k: sum(v[k] for v in blocks.values()) for k in next(iter(blocks.values())) if k.startswith("gq_")}
        n_jobs = sum(sum(sum(x) for x in d.values()) for d in jobs.values())
        inside = sum(sum(sum(x) for w, x in d.items() if w.startswith(fips)) for d in jobs.values())
        local = {k: sum(v["jobs"].get(k, 0) for w, v in work_blocks.items() if w.startswith(fips)) for k in ["C000"] + list(CNS)}
        print(f"{name}: {len(blocks)} blocks, {pop} residents, {occ} occupied homes, group quarters {gq}")
        print(f"  residents' jobs {n_jobs} (in the county {inside / n_jobs:.0%}), {len(work_blocks)} work blocks; "
              f"jobs located in the county {local['C000']}: retail {local['CNS07']}, food and lodging {local['CNS18']}, "
              f"health {local['CNS16']}, recreation {local['CNS17']}")
        print(f"  schools: {sum(s['public'] for s in schools)} public, {sum(not s['public'] for s in schools)} private, "
              f"districts {sorted(districts)}  -> {dest}")

if __name__ == "__main__":
    main(sys.argv[1])
