import { FileBlob, SpreadsheetFile } from "@oai/artifact-tool";

const workbookPath = "outputs/RunScope_Baker_environment_processed.xlsx";
const workbook = await SpreadsheetFile.importXlsx(await FileBlob.load(workbookPath));

const expectedSheets = [
  "요약",
  "참가자_분리",
  "환경_조건",
  "4단계_이벤트",
  "속도별_기준",
  "사례_방법",
];
const actualSheets = workbook.worksheets.items.map((sheet) => sheet.name);
for (const name of expectedSheets) {
  if (!actualSheets.includes(name)) throw new Error(`Missing sheet: ${name}`);
}

const eventValues = workbook.worksheets.getItem("4단계_이벤트").getUsedRange().values;
const eventHeader = eventValues[3];
const eventRows = eventValues.slice(4).filter((row) => row[0] != null);
if (eventRows.length !== 9390) throw new Error(`Expected 9390 event rows, got ${eventRows.length}`);
const eventIdIndex = eventHeader.indexOf("event_id");
const qcIndex = eventHeader.indexOf("qc_label");
const completePhase4Index = eventHeader.indexOf("stage4_complete_recovery_available");
const uniqueEventIds = new Set(eventRows.map((row) => row[eventIdIndex]));
if (uniqueEventIds.size !== 9390) throw new Error(`Event IDs are not unique: ${uniqueEventIds.size}`);

const qcCounts = eventRows.reduce((counts, row) => {
  const label = String(row[qcIndex]);
  counts[label] = (counts[label] ?? 0) + 1;
  return counts;
}, {});
if (qcCounts.good_extraction_case !== 9353 || qcCounts.review_required !== 37) {
  throw new Error(`Unexpected QC counts: ${JSON.stringify(qcCounts)}`);
}
const completePhase4 = eventRows.filter((row) => row[completePhase4Index] === true).length;
if (completePhase4 !== 0) throw new Error(`Expected 0 complete phase-4 windows, got ${completePhase4}`);

const subjectRows = workbook.worksheets.getItem("참가자_분리").getUsedRange().values
  .slice(4).filter((row) => row[0] != null);
if (subjectRows.length !== 15) throw new Error(`Expected 15 subjects, got ${subjectRows.length}`);

const conditionRows = workbook.worksheets.getItem("환경_조건").getUsedRange().values
  .slice(4).filter((row) => row[0] != null);
if (conditionRows.length !== 215) throw new Error(`Expected 215 condition rows, got ${conditionRows.length}`);

const referenceRows = workbook.worksheets.getItem("속도별_기준").getUsedRange().values
  .slice(4).filter((row) => row[0] != null);
if (referenceRows.length !== 77) throw new Error(`Expected 77 reference rows, got ${referenceRows.length}`);

const errors = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",
  options: { useRegex: true, maxResults: 300 },
  summary: "saved workbook formula error scan",
});

console.log(JSON.stringify({
  workbookPath,
  sheets: actualSheets,
  eventRows: eventRows.length,
  uniqueEventIds: uniqueEventIds.size,
  qcCounts,
  completePhase4,
  subjectRows: subjectRows.length,
  conditionRows: conditionRows.length,
  referenceRows: referenceRows.length,
  formulaErrorScan: errors.ndjson,
}, null, 2));
