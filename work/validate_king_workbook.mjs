import { FileBlob, SpreadsheetFile } from "@oai/artifact-tool";

const workbookPath = "outputs/RunScope_King_event_timing_processed.xlsx";
const workbook = await SpreadsheetFile.importXlsx(await FileBlob.load(workbookPath));

const expected = {
  "요약": { minRows: 38 },
  "참가자_분리": { minRows: 18 },
  "조건_요약": { minRows: 88 },
  "4단계_이벤트": { minRows: 4495 },
  "검출_정확도": { minRows: 32 },
  "속도별_기준": { minRows: 40 },
  "사례": { minRows: 31 },
  "방법_QC": { minRows: 32 },
};

const actualNames = workbook.worksheets.items.map((sheet) => sheet.name);
for (const name of Object.keys(expected)) {
  if (!actualNames.includes(name)) throw new Error(`Missing sheet: ${name}`);
  const values = workbook.worksheets.getItem(name).getUsedRange()?.values ?? [];
  if (values.length < expected[name].minRows) {
    throw new Error(`Sheet ${name} has only ${values.length} used rows`);
  }
}

const eventValues = workbook.worksheets.getItem("4단계_이벤트").getUsedRange().values;
const eventHeader = eventValues[3];
const eventRows = eventValues.slice(4).filter((row) => row[0] != null);
if (eventRows.length !== 4491) throw new Error(`Expected 4491 event rows, got ${eventRows.length}`);
const eventIdIndex = eventHeader.indexOf("event_id");
const uniqueIds = new Set(eventRows.map((row) => row[eventIdIndex]));
if (uniqueIds.size !== 4491) throw new Error(`Event IDs are not unique: ${uniqueIds.size}`);

const subjectRows = workbook.worksheets.getItem("참가자_분리").getUsedRange().values.slice(4).filter((row) => row[0] != null);
if (subjectRows.length !== 14) throw new Error(`Expected 14 subjects, got ${subjectRows.length}`);

const errors = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",
  options: { useRegex: true, maxResults: 300 },
  summary: "saved workbook formula error scan",
});

console.log(JSON.stringify({
  workbookPath,
  sheets: actualNames,
  eventRows: eventRows.length,
  uniqueEventIds: uniqueIds.size,
  subjectRows: subjectRows.length,
  formulaErrorScan: errors.ndjson,
}, null, 2));
