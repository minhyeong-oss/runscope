import { FileBlob, SpreadsheetFile } from "@oai/artifact-tool";

const path = "../Data for Initial contact and toe off event identification for treadmill running at different speeds/All Subjects All Speeds Combined Data File.xlsx";
const input = await FileBlob.load(path);
const workbook = await SpreadsheetFile.importXlsx(input);

const overview = await workbook.inspect({
  kind: "workbook,sheet,table,definedName",
  maxChars: 12000,
  tableMaxRows: 8,
  tableMaxCols: 12,
  tableMaxCellChars: 120,
});
console.log("=== OVERVIEW ===");
console.log(overview.ndjson);

for (const sheet of workbook.worksheets.items) {
  console.log(`=== SHEET ${sheet.name} ===`);
  const used = sheet.getUsedRange();
  const values = used?.values ?? [];
  const rowCount = values.length;
  const colCount = values.reduce((m, row) => Math.max(m, row?.length ?? 0), 0);
  console.log(JSON.stringify({ sheet: sheet.name, rowCount, colCount }));
  const sampleRows = [];
  const rowIndexes = [...new Set([0, 1, 2, 3, 4, 5, 6, 7, Math.floor(rowCount / 2), rowCount - 2, rowCount - 1])]
    .filter((i) => i >= 0 && i < rowCount);
  for (const i of rowIndexes) {
    sampleRows.push({ row1: i + 1, values: (values[i] ?? []).slice(0, 40) });
  }
  console.log(JSON.stringify(sampleRows));
}

function quantile(sorted, p) {
  if (!sorted.length) return null;
  const x = (sorted.length - 1) * p;
  const lo = Math.floor(x);
  const hi = Math.ceil(x);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (x - lo);
}

function summarizeNumbers(values) {
  const clean = values.filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
  return {
    n: clean.length,
    min: clean[0] ?? null,
    q05: quantile(clean, 0.05),
    q50: quantile(clean, 0.5),
    q95: quantile(clean, 0.95),
    max: clean.at(-1) ?? null,
  };
}

function distinct(rows, index) {
  return [...new Set(rows.map((r) => r[index]).filter((v) => v !== null && v !== undefined))]
    .sort((a, b) => (typeof a === "number" && typeof b === "number") ? a - b : String(a).localeCompare(String(b)));
}

const detailRows = [];
for (const name of ["FFS", "RFS"]) {
  const sheet = workbook.worksheets.getItem(name);
  const endRow = name === "FFS" ? 3405 : 3187;
  const values = sheet.getRange(`A1:N${endRow}`).values;
  const rows = values.slice(1).filter((r) => r[0] !== null && r[0] !== undefined);
  for (const r of rows) detailRows.push({ sourceSheet: name, row: r });
  console.log(`=== DETAIL SUMMARY ${name} ===`);
  console.log(JSON.stringify({
    rows: rows.length,
    subjects: distinct(rows, 0),
    speeds: distinct(rows, 1),
    selfReported: distinct(rows, 2),
    feet: distinct(rows, 4),
    measuredCategories: distinct(rows, 13),
    stanceDurationTOFP: summarizeNumbers(rows.map((r) => r[11] - r[9])),
    icMilnerOffsetMinusICFP: summarizeNumbers(rows.map((r) => r[6] - r[9])),
    icAltman2MinusICFP: summarizeNumbers(rows.map((r) => r[8] - r[9])),
    toFellinMinusTOFP: summarizeNumbers(rows.map((r) => r[10] - r[11])),
  }));
}

const groupMap = new Map();
for (const item of detailRows) {
  const r = item.row;
  const key = `${r[0]}|${r[1]}|${r[4]}`;
  if (!groupMap.has(key)) groupMap.set(key, []);
  groupMap.get(key).push(item);
}

const groupStats = [];
const recovery = [];
const cycle = [];
let invalidStance = 0;
let missingNext = 0;
let invalidNext = 0;
let nonSequentialIndex = 0;
let mixedSheetGroups = 0;
for (const [key, items] of groupMap) {
  items.sort((a, b) => a.row[3] - b.row[3] || a.row[9] - b.row[9]);
  const sheets = [...new Set(items.map((x) => x.sourceSheet))];
  if (sheets.length > 1) mixedSheetGroups++;
  let localInvalid = 0;
  for (let i = 0; i < items.length; i++) {
    const r = items[i].row;
    if (!(r[9] < r[11])) {
      invalidStance++;
      localInvalid++;
    }
    const next = items[i + 1]?.row;
    if (!next) {
      missingNext++;
      continue;
    }
    if (next[3] !== r[3] + 1) nonSequentialIndex++;
    if (!(r[11] < next[9])) {
      invalidNext++;
      localInvalid++;
    } else {
      recovery.push(next[9] - r[11]);
      cycle.push(next[9] - r[9]);
    }
  }
  groupStats.push({ key, n: items.length, sheets, localInvalid });
}

console.log("=== COMBINED EVENT FEASIBILITY ===");
console.log(JSON.stringify({
  rows: detailRows.length,
  groupsSubjectSpeedFoot: groupMap.size,
  groupSize: summarizeNumbers(groupStats.map((x) => x.n)),
  invalidStance,
  missingNext,
  invalidNext,
  nonSequentialIndex,
  mixedSheetGroups,
  completeICtoNextSameFootIC: recovery.length,
  recoveryDuration: summarizeNumbers(recovery),
  gaitCycleDuration: summarizeNumbers(cycle),
}));

const allValues = workbook.worksheets.getItem("All data").getRange("A1:J4492").values;
const allRows = allValues.slice(1).filter((r) => r[0] !== null && r[0] !== undefined);
const detailKeyCounts = new Map();
for (const { row: r } of detailRows) {
  const k = `${r[0]}|${r[1]}|${Number(r[9]).toFixed(6)}|${Number(r[11]).toFixed(6)}`;
  detailKeyCounts.set(k, (detailKeyCounts.get(k) ?? 0) + 1);
}
let allMatched = 0;
let allUnmatched = 0;
for (const r of allRows) {
  const k = `${r[0]}|${r[1]}|${Number(r[6]).toFixed(6)}|${Number(r[8]).toFixed(6)}`;
  if (detailKeyCounts.has(k)) allMatched++;
  else allUnmatched++;
}
console.log("=== ALL DATA COMPARISON ===");
console.log(JSON.stringify({
  rows: allRows.length,
  subjects: distinct(allRows, 0),
  speeds: distinct(allRows, 1),
  selfReported: distinct(allRows, 2),
  measuredCategories: distinct(allRows, 9),
  matchedToDetailBySubjectSpeedICFPTOFP: allMatched,
  unmatched: allUnmatched,
}));

const allGroups = new Map();
for (const r of allRows) {
  const key = `${r[0]}|${r[1]}`;
  if (!allGroups.has(key)) allGroups.set(key, []);
  allGroups.get(key).push(r);
}

let nonMonotonicIC = 0;
let invalidOfficialStance = 0;
let invalidOfficialNextSameFoot = 0;
let completeOfficialCycles = 0;
let rowParityCycles = 0;
let groupsWithStepGapOutlier = 0;
const stepGapOutliers = [];
const officialStance = [];
const officialStep = [];
const officialRecovery = [];
const officialCycle = [];
const milnerError = [];
const fellinError = [];
let goodBoth20ms = 0;
let reviewEither20ms = 0;
let icWithin10ms = 0;
let icWithin20ms = 0;
let toWithin10ms = 0;
let toWithin20ms = 0;
const officialGroupSizes = [];
for (const rows of allGroups.values()) {
  rows.sort((a, b) => a[6] - b[6]);
  officialGroupSizes.push(rows.length);
  const localSteps = [];
  for (let i = 0; i < rows.length; i++) {
    const r = rows[i];
    const stance = r[8] - r[6];
    officialStance.push(stance);
    if (!(stance > 0)) invalidOfficialStance++;
    const icErr = r[3] - r[6];
    const toErr = r[7] - r[8];
    milnerError.push(icErr);
    fellinError.push(toErr);
    if (Math.abs(icErr) <= 0.0100000001) icWithin10ms++;
    if (Math.abs(icErr) <= 0.0200000001) icWithin20ms++;
    if (Math.abs(toErr) <= 0.0100000001) toWithin10ms++;
    if (Math.abs(toErr) <= 0.0200000001) toWithin20ms++;
    if (Math.abs(icErr) <= 0.0200000001 && Math.abs(toErr) <= 0.0200000001) goodBoth20ms++;
    else reviewEither20ms++;
    if (i + 1 < rows.length) {
      const step = rows[i + 1][6] - r[6];
      officialStep.push(step);
      localSteps.push(step);
      if (!(step > 0)) nonMonotonicIC++;
    }
    if (i + 2 < rows.length) {
      const nextSame = rows[i + 2][6];
      if (nextSame > r[8]) {
        completeOfficialCycles++;
        rowParityCycles++;
        officialRecovery.push(nextSame - r[8]);
        officialCycle.push(nextSame - r[6]);
      } else {
        invalidOfficialNextSameFoot++;
      }
    }
  }
  const sorted = localSteps.filter((x) => x > 0).sort((a, b) => a - b);
  const med = quantile(sorted, 0.5);
  const localOutliers = localSteps
    .map((x, i) => ({ intervalAfterRowInGroup: i + 1, dt: x, median: med, fromICFP: rows[i][6], toICFP: rows[i + 1][6] }))
    .filter((x) => !(x.dt >= med * 0.65 && x.dt <= med * 1.35));
  if (localOutliers.length) {
    groupsWithStepGapOutlier++;
    stepGapOutliers.push({ subject: rows[0][0], speed: rows[0][1], localOutliers });
  }
}

console.log("=== OFFICIAL ALL DATA 4-PHASE INPUT CHECK ===");
console.log(JSON.stringify({
  groupsSubjectSpeed: allGroups.size,
  groupSize: summarizeNumbers(officialGroupSizes),
  nonMonotonicIC,
  invalidStance: invalidOfficialStance,
  completeCyclesUsingICPlus2: completeOfficialCycles,
  incompleteTailRowsExpected: allRows.length - completeOfficialCycles,
  invalidNextSameFoot: invalidOfficialNextSameFoot,
  groupsWithStepGapOutlier35pct: groupsWithStepGapOutlier,
  stanceDuration: summarizeNumbers(officialStance),
  consecutiveICStepDuration: summarizeNumbers(officialStep),
  inferredRecoveryToICPlus2: summarizeNumbers(officialRecovery),
  inferredSameFootCycle: summarizeNumbers(officialCycle),
  milnerMinusICFP: summarizeNumbers(milnerError),
  fellinMinusTOFP: summarizeNumbers(fellinError),
  algorithmAgreementBothWithin20ms: goodBoth20ms,
  algorithmReviewEitherBeyond20ms: reviewEither20ms,
  icWithin10ms,
  icWithin20ms,
  toWithin10ms,
  toWithin20ms,
  stepGapOutliers,
}));

const perSpeed = new Map();
for (const r of allRows) {
  if (!perSpeed.has(r[1])) perSpeed.set(r[1], { n: 0, stance: [], step: [], cycle: [], good: 0, review: 0 });
  const s = perSpeed.get(r[1]);
  s.n++;
  s.stance.push(r[8] - r[6]);
  const good = Math.abs(r[3] - r[6]) <= 0.0200000001 && Math.abs(r[7] - r[8]) <= 0.0200000001;
  if (good) s.good++;
  else s.review++;
}
for (const rows of allGroups.values()) {
  rows.sort((a, b) => a[6] - b[6]);
  const s = perSpeed.get(rows[0][1]);
  for (let i = 0; i + 1 < rows.length; i++) s.step.push(rows[i + 1][6] - rows[i][6]);
  for (let i = 0; i + 2 < rows.length; i++) s.cycle.push(rows[i + 2][6] - rows[i][6]);
}
console.log("=== OFFICIAL PER SPEED ===");
for (const [speed, s] of [...perSpeed.entries()].sort((a, b) => a[0] - b[0])) {
  console.log(JSON.stringify({ speed, n: s.n, stance: summarizeNumbers(s.stance), step: summarizeNumbers(s.step), cycle: summarizeNumbers(s.cycle), good20ms: s.good, review20ms: s.review }));
}

let highConfidenceSurrogateCycles = 0;
let highConfidenceSurrogateAndAlgorithmGood = 0;
let highConfidenceSurrogateAndAlgorithmReview = 0;
const cleanCycleDurations = [];
for (const rows of allGroups.values()) {
  rows.sort((a, b) => a[6] - b[6]);
  const steps = [];
  for (let i = 0; i + 1 < rows.length; i++) steps.push(rows[i + 1][6] - rows[i][6]);
  const med = quantile(steps.filter((x) => x > 0).sort((a, b) => a - b), 0.5);
  for (let i = 0; i + 2 < rows.length; i++) {
    const noGap = steps[i] >= med * 0.65 && steps[i] <= med * 1.35 && steps[i + 1] >= med * 0.65 && steps[i + 1] <= med * 1.35;
    const valid = noGap && rows[i][6] < rows[i][8] && rows[i][8] < rows[i + 2][6];
    if (!valid) continue;
    highConfidenceSurrogateCycles++;
    cleanCycleDurations.push(rows[i + 2][6] - rows[i][6]);
    const algorithmGood = Math.abs(rows[i][3] - rows[i][6]) <= 0.0200000001 && Math.abs(rows[i][7] - rows[i][8]) <= 0.0200000001;
    if (algorithmGood) highConfidenceSurrogateAndAlgorithmGood++;
    else highConfidenceSurrogateAndAlgorithmReview++;
  }
}
console.log("=== CLEAN SURROGATE CYCLES ===");
console.log(JSON.stringify({
  highConfidenceSurrogateCycles,
  excludedForTailOrGap: allRows.length - highConfidenceSurrogateCycles,
  cycleDuration: summarizeNumbers(cleanCycleDurations),
  algorithmGoodWithin20ms: highConfidenceSurrogateAndAlgorithmGood,
  algorithmReviewBeyond20ms: highConfidenceSurrogateAndAlgorithmReview,
}));
