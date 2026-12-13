import fs from "node:fs/promises";
import path from "node:path";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const baseDir = ".";
const derivedDir = path.join(baseDir, "work", "king_derived");
const outputDir = path.join(baseDir, "outputs");
const previewDir = path.join(baseDir, "work", "king_previews");
const fontFamily = "Arial";

function parseCsv(text) {
  const rows = [];
  let row = [];
  let field = "";
  let quoted = false;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') {
        field += '"';
        i += 1;
      } else if (ch === '"') {
        quoted = false;
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      quoted = true;
    } else if (ch === ",") {
      row.push(field);
      field = "";
    } else if (ch === "\n") {
      row.push(field.replace(/\r$/, ""));
      rows.push(row);
      row = [];
      field = "";
    } else {
      field += ch;
    }
  }
  if (field.length || row.length) {
    row.push(field.replace(/\r$/, ""));
    rows.push(row);
  }
  return rows;
}

function coerce(value) {
  if (value === "") return null;
  if (value === "True") return true;
  if (value === "False") return false;
  if (/^-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(value)) return Number(value);
  if (value.startsWith("=")) return `'${value}`;
  return value;
}

async function loadCsv(name) {
  const parsed = parseCsv(await fs.readFile(path.join(derivedDir, name), "utf8"));
  const headers = parsed[0];
  const rows = parsed.slice(1).filter((row) => row.some((cell) => cell !== ""));
  return { headers, rows: rows.map((row) => headers.map((_, index) => coerce(row[index] ?? ""))) };
}

function columnName(indexOneBased) {
  let n = indexOneBased;
  let result = "";
  while (n > 0) {
    n -= 1;
    result = String.fromCharCode(65 + (n % 26)) + result;
    n = Math.floor(n / 26);
  }
  return result;
}

function borders() {
  return {
    insideHorizontal: { style: "thin", color: "#E3E8F0" },
    top: { style: "thin", color: "#A9B8CC" },
    bottom: { style: "thin", color: "#A9B8CC" },
    left: { style: "thin", color: "#A9B8CC" },
    right: { style: "thin", color: "#A9B8CC" },
  };
}

function widthFor(header, values) {
  const lower = header.toLowerCase();
  if (lower.includes("rule") || lower.includes("reason") || lower.includes("warning") || lower.includes("interpretation")) return 40;
  if (lower.includes("dataset") || lower.includes("source") || lower.includes("method") || lower.includes("recommended")) return 30;
  if (lower.includes("event_id") || lower.includes("condition_id")) return 24;
  const lengths = values.slice(0, 300).map((value) => (value == null ? 0 : String(value).length));
  return Math.min(26, Math.max(10, Math.max(header.length, ...lengths, 8) + 2));
}

function formatColumn(range, header) {
  const lower = header.toLowerCase();
  if (lower.includes("time_s") || lower.endsWith("_s") || lower.includes("duration_s") || lower.includes("interval_s")) {
    range.format.numberFormat = "0.0000";
  } else if (lower.includes("_ms")) {
    range.format.numberFormat = "0.0";
  } else if (lower.includes("pct")) {
    range.format.numberFormat = "0.00";
  } else if (lower.includes("fraction")) {
    range.format.numberFormat = "0.0000";
  } else if (lower.includes("count") || lower.includes("number") || lower.includes("index") || lower.includes("row") || lower === "fold_5" || lower.startsWith("n_")) {
    range.format.numberFormat = "0";
  } else if (lower.includes("speed_m_s") || lower.includes("mean") || lower.includes("std") || lower.includes("median") || lower.includes("q10") || lower.includes("q90") || lower.includes("mae")) {
    range.format.numberFormat = "0.000";
  }
}

function styleTitle(sheet, title, note) {
  sheet.showGridLines = false;
  sheet.getRange("A2").values = [[title]];
  sheet.getRange("A2").format.font = { name: fontFamily, size: 15, bold: true, color: "#172033" };
  sheet.getRange("A3").values = [[note]];
  sheet.getRange("A3").format.font = { name: fontFamily, size: 9, italic: true, color: "#5B6475" };
  sheet.getRange("A3:AZ3").format.borders = { bottom: { style: "thin", color: "#BCC5D3" } };
}

function writeDataSheet(workbook, config) {
  const { name, title, note, data, columns, tableName, freezeColumns = 2 } = config;
  const sheet = workbook.worksheets.add(name);
  styleTitle(sheet, title, note);
  const selected = columns ?? data.headers;
  const indices = selected.map((header) => data.headers.indexOf(header));
  if (indices.some((index) => index < 0)) throw new Error(`Missing expected column in ${name}`);
  const body = data.rows.map((row) => indices.map((index) => row[index]));
  const matrix = [selected, ...body];
  const startRow = 5;
  const endRow = startRow + matrix.length - 1;
  const endCol = columnName(selected.length);
  sheet.getRange(`A${startRow}:${endCol}${endRow}`).values = matrix;
  sheet.getRange(`A${startRow}:${endCol}${endRow}`).format.font = { name: fontFamily, size: 9, color: "#1F2937" };
  sheet.getRange(`A${startRow}:${endCol}${endRow}`).format.verticalAlignment = "center";
  sheet.getRange(`A${startRow}:${endCol}${startRow}`).format = {
    fill: "#203A5F",
    font: { name: fontFamily, size: 9, bold: true, color: "#FFFFFF" },
    horizontalAlignment: "center",
    verticalAlignment: "center",
    wrapText: true,
    borders: { bottom: { style: "medium", color: "#172033" } },
    rowHeight: 34,
  };
  sheet.getRange(`A${startRow}:${endCol}${endRow}`).format.borders = { insideHorizontal: { style: "thin", color: "#E4E9F0" } };
  selected.forEach((header, index) => {
    const col = columnName(index + 1);
    const range = sheet.getRange(`${col}${startRow + 1}:${col}${endRow}`);
    range.format.columnWidth = widthFor(header, body.map((row) => row[index]));
    formatColumn(range, header);
  });
  sheet.freezePanes.freezeRows(startRow);
  sheet.freezePanes.freezeColumns(freezeColumns);
  const table = sheet.tables.add(`A${startRow}:${endCol}${endRow}`, true, tableName);
  table.showFilterButton = true;
  return { sheet, startRow, endRow, selected };
}

function addStatusFormatting(result, header, rules) {
  const index = result.selected.indexOf(header);
  if (index < 0) return;
  const col = columnName(index + 1);
  const range = result.sheet.getRange(`${col}${result.startRow + 1}:${col}${result.endRow}`);
  for (const rule of rules) {
    range.conditionalFormats.add("containsText", {
      text: rule.text,
      format: { fill: rule.fill, font: { color: rule.color, bold: rule.bold ?? false } },
    });
  }
}

const summaryData = JSON.parse(await fs.readFile(path.join(derivedDir, "summary.json"), "utf8"));
const subjects = await loadCsv("subject_manifest.csv");
const conditions = await loadCsv("condition_summary.csv");
const events = await loadCsv("four_stage_events.csv");
const detection = await loadCsv("detection_accuracy.csv");
const references = await loadCsv("speed_reference.csv");
const cases = await loadCsv("case_examples.csv");

const workbook = Workbook.create();
const summary = workbook.worksheets.add("요약");
summary.getRange("A1:L58").format.font = { name: fontFamily, size: 9, color: "#1F2937" };
summary.getRange("A1:L58").format.verticalAlignment = "center";
styleTitle(summary, "RunScope 4번째 데이터 처리 결과", "IC/TO force-plate 정답과 외부 추정 2→3 경계를 명확히 구분한 가공본입니다.");
summary.tabColor = "#203A5F";

const cards = [
  ["A5:B6", "참가자", summaryData.subjects, "명"],
  ["D5:E6", "속도 조건", summaryData.conditions, "14명 × 6속도"],
  ["G5:H6", "접촉 사건", summaryData.contacts, "건"],
  ["J5:K6", "고신뢰 4단계", summaryData.high_confidence_four_stage_cycles, "부분 추정"],
  ["A8:B9", "strict good", summaryData.strict_good_10ms, "IC·TO 모두 ±10 ms"],
  ["D8:E9", "good 합계", summaryData.good_20ms_total, "IC·TO 모두 ±20 ms"],
  ["G8:H9", "검출 review", summaryData.review_over_20ms, "20 ms 초과"],
  ["J8:K9", "고정 분할", "10 / 2 / 2", "train / val / test"],
];
for (const [address, label, value, note] of cards) {
  const [start] = address.split(":");
  const match = start.match(/([A-Z]+)(\d+)/);
  const col = match[1];
  const row = Number(match[2]);
  const colIndex = col.charCodeAt(0) - 64;
  const noteCol = columnName(colIndex + 1);
  summary.getRange(address).format = {
    fill: "#EDF3FA",
    font: { name: fontFamily, color: "#172033" },
    borders: { preset: "outside", style: "thin", color: "#A9B8CC" },
  };
  summary.getRange(`${col}${row}`).values = [[label]];
  summary.getRange(`${col}${row}`).format.font = { name: fontFamily, size: 9, bold: true, color: "#365B84" };
  summary.getRange(`${col}${row + 1}`).values = [[value]];
  summary.getRange(`${col}${row + 1}`).format.font = { name: fontFamily, size: 14, bold: true, color: "#172033" };
  summary.getRange(`${noteCol}${row + 1}`).values = [[note]];
  summary.getRange(`${noteCol}${row + 1}`).format.font = { name: fontFamily, size: 8, color: "#5B6475" };
}

summary.getRange("A12:G12").values = [["4단계", "시작", "끝", "경계 출처", "원본 정답?", "사용 열", "행동"]];
summary.getRange("A13:G16").values = [
  ["1 착지", "ICFP", "IC 사건", "force plate", true, "stage1_landing_event_s", "정답 사건으로 사용"],
  ["2 버티기", "ICFP", "2→3 추정 경계", "Fukuchi 속도별 중앙값", false, "stage2_support_*", "inferred 표시"],
  ["3 밀어내기", "2→3 추정 경계", "TOFP", "추정 시작 + force plate TO", false, "stage3_propulsion_*", "시작은 정답 아님"],
  ["4 회수", "TOFP", "같은 발 다음 ICFP", "force plate + 보조시트 L/R", true, "stage4_recovery_*", "cycle QC 확인"],
];
summary.getRange("A12:G16").format.borders = borders();
summary.getRange("A12:G12").format = { fill: "#203A5F", font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center" };
summary.getRange("A12:G16").format.wrapText = true;

summary.getRange("A19:D19").values = [["검출 분류", "규칙", "건수", "의미"]];
summary.getRange("A20:D22").values = [
  ["strict_good_10ms", "|ICMilner−ICFP|와 |TOFellin−TOFP| 모두 ≤10 ms", summaryData.strict_good_10ms, "가장 엄격한 검출 사례"],
  ["good_20ms 포함", "두 오차 모두 ≤20 ms", summaryData.good_20ms_total, "기본 usable 후보"],
  ["review_over_20ms", "둘 중 하나라도 >20 ms", summaryData.review_over_20ms, "오류 분석·재검토"],
];
summary.getRange("A19:D22").format.borders = borders();
summary.getRange("A19:D19").format = { fill: "#203A5F", font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center" };
summary.getRange("A19:D22").format.wrapText = true;

summary.getRange("A25:C25").values = [["반드시 지킬 것", "이유", "실행"]];
summary.getRange("A26:C32").values = [
  ["사람 단위 분리", "행 단위 분리는 참가자 누수", "split 또는 fold_5 사용"],
  ["RFS/nRFS를 good/bad로 쓰지 않기", "착지 유형이지 품질 아님", "검출 quality 열 사용"],
  ["2→3 경계 inferred 표시", "AP force waveform 없음", "ground_truth_available=False 유지"],
  ["같은 속도끼리 비교", "속도에 따라 cadence·stance 변화", "speed_code로 층화"],
  ["조건 끝 168행 제외", "다음 같은 발 IC 없음", "cycle_complete_qc 확인"],
  ["contact gap 1행 검토", "반대발 사건 1건 누락 추정", "review_contact_gap 분리"],
  ["q10–q90 진단 금지", "14명 탐색 표본", "typical/review 후보로만 표현"],
];
summary.getRange("A25:C32").format.borders = borders();
summary.getRange("A25:C25").format = { fill: "#203A5F", font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center" };
summary.getRange("A25:C32").format.wrapText = true;

summary.getRange("A35:C35").values = [["출처", "주소", "비고"]];
summary.getRange("A36:C39").values = [
  ["Mendeley Data", "https://data.mendeley.com/datasets/pxy6j5hyjz/1", "CC BY 4.0"],
  ["원 논문", "https://pubmed.ncbi.nlm.nih.gov/31076169/", "King et al., 2019"],
  ["공식 이벤트 시트", "All data!A1:J4492", "4,491 contacts"],
  ["2→3 추정 참조", "RunScope_Fukuchi_reference_metrics.csv", summaryData.phase23_surrogate_reference],
];
summary.getRange("A35:C39").format.borders = borders();
summary.getRange("A35:C35").format = { fill: "#203A5F", font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center" };
summary.getRange("A35:C39").format.wrapText = true;
summary.getRange("A1:L58").format.columnWidth = 16;
summary.getRange("A1:A58").format.columnWidth = 22;
summary.getRange("B1:B58").format.columnWidth = 30;
summary.getRange("C1:C58").format.columnWidth = 38;
summary.getRange("D1:G58").format.columnWidth = 24;

const subjectSheet = writeDataSheet(workbook, {
  name: "참가자_분리",
  title: "참가자 split / fold",
  note: "같은 참가자의 6개 속도와 모든 접촉은 동일 split에 유지됩니다.",
  data: subjects,
  tableName: "SubjectManifestTable",
  freezeColumns: 4,
});
addStatusFormatting(subjectSheet, "split", [
  { text: "train", fill: "#E5F3EA", color: "#17613A" },
  { text: "validation", fill: "#FFF1CC", color: "#7A4E00" },
  { text: "test", fill: "#E8E6F6", color: "#4D3D8F" },
]);

const conditionSheet = writeDataSheet(workbook, {
  name: "조건_요약",
  title: "참가자 × 속도 조건 요약",
  note: "event를 독립 참가자로 세지 않고 84개 participant-speed 조건을 요약했습니다.",
  data: conditions,
  tableName: "ConditionSummaryTable",
  freezeColumns: 4,
});

const eventColumns = [
  "event_id", "subject_id", "speed_m_s", "contact_index", "absolute_foot_side", "split",
  "detection_quality", "cycle_qc_label", "recommended_use", "ic_forceplate_s",
  "phase23_boundary_estimated_s", "to_forceplate_s", "next_same_foot_ic_s",
  "stage2_support_duration_estimated_s", "stage3_propulsion_duration_estimated_s",
  "stage4_recovery_duration_s", "phase23_boundary_fraction_stance",
  "phase23_boundary_ground_truth_available", "ic_milner_s", "ic_milner_error_ms",
  "to_fellin_s", "to_fellin_error_ms", "good_detection_20ms",
  "high_confidence_four_stage_cycle", "foot_match_method", "source_row",
];
const eventSheet = writeDataSheet(workbook, {
  name: "4단계_이벤트",
  title: "부분 실측 + 부분 추정 4단계 이벤트",
  note: "IC·TO·같은 발 다음 IC는 원자료 연결값이고, 2→3 경계만 Fukuchi 속도별 중앙값으로 추정했습니다.",
  data: events,
  columns: eventColumns,
  tableName: "FourStageEventsTable",
  freezeColumns: 5,
});
addStatusFormatting(eventSheet, "detection_quality", [
  { text: "strict_good", fill: "#E5F3EA", color: "#17613A", bold: true },
  { text: "good_20ms", fill: "#EDF3FA", color: "#365B84" },
  { text: "review", fill: "#FDE8E7", color: "#A61B1B", bold: true },
]);
addStatusFormatting(eventSheet, "cycle_qc_label", [
  { text: "complete_surrogate", fill: "#E5F3EA", color: "#17613A" },
  { text: "incomplete", fill: "#FFF1CC", color: "#7A4E00" },
  { text: "review_contact_gap", fill: "#FDE8E7", color: "#A61B1B", bold: true },
]);

const detectionSheet = writeDataSheet(workbook, {
  name: "검출_정확도",
  title: "알고리즘별 force-plate 대비 검출 정확도",
  note: "이 표의 good/review는 러닝폼이 아니라 이벤트 시각 오차만 평가합니다.",
  data: detection,
  tableName: "DetectionAccuracyTable",
  freezeColumns: 4,
});

const referenceSheet = writeDataSheet(workbook, {
  name: "속도별_기준",
  title: "속도별 participant-level 탐색 기준",
  note: "각 속도에서 14명을 표본으로 계산한 q10–q90이며 임상 정상범위가 아닙니다.",
  data: references,
  tableName: "SpeedReferenceTable",
  freezeColumns: 4,
});

const caseSheet = writeDataSheet(workbook, {
  name: "사례",
  title: "검출 good / review / 경계 누락 사례",
  note: "condition-end 누락과 contact gap은 나쁜 달리기가 아니라 데이터 경계·관측 QC입니다.",
  data: cases,
  tableName: "CaseExamplesTable",
  freezeColumns: 3,
});
addStatusFormatting(caseSheet, "case_type", [
  { text: "strict_good", fill: "#E5F3EA", color: "#17613A", bold: true },
  { text: "usable_good", fill: "#EDF3FA", color: "#365B84" },
  { text: "review", fill: "#FDE8E7", color: "#A61B1B", bold: true },
  { text: "incomplete", fill: "#FFF1CC", color: "#7A4E00" },
]);

const method = workbook.worksheets.add("방법_QC");
styleTitle(method, "방법·QC·출처", "원본 통합문서는 수정하지 않았고, All data 사건과 보조시트 L/R만 고유 키로 연결했습니다.");
method.getRange("A1:H56").format.font = { name: fontFamily, size: 9, color: "#1F2937" };
method.getRange("A5:C5").values = [["항목", "값", "행동"]];
method.getRange("A6:C14").values = [
  ["공식 사건 시트", "All data!A1:J4492", "IC/TO/foot-strike 값은 여기만 사용"],
  ["참가자·속도", "14명 × 6속도 = 84조건", "사람 단위 분리"],
  ["접촉", "4,491건", "중복 0·결측 0"],
  ["좌우 복원", "L 2,258 / R 2,233", "FFS/RFS Foot 열만 보조 사용"],
  ["좌우 엄격 키", "4,439건", "strict_gt_key"],
  ["좌우 fallback", "52건", "고유 subject+speed+ICFP"],
  ["완전 same-foot cycle", "4,323건", "말단 168건 제외"],
  ["contact gap", "1건", "review_contact_gap"],
  ["2→3 원본 경계", "없음", "외부 추정임을 표시"],
];
method.getRange("A5:C14").format.borders = borders();
method.getRange("A5:C5").format = { fill: "#203A5F", font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center" };
method.getRange("A5:C14").format.wrapText = true;

method.getRange("A17:D17").values = [["QC 열", "통과", "실패", "실패 시 행동"]];
method.getRange("A18:D23").values = [
  ["event_order_qc", "ICFP < TOFP", "순서 역전", "원본 확인·제외"],
  ["good_detection_20ms", "IC·TO 모두 ±20 ms", "하나라도 초과", "검출 오류 분석"],
  ["cycle_complete_qc", "같은 발 다음 IC 존재", "조건 끝", "4단계 전체 분석 제외"],
  ["contact_sequence_qc", "같은 발 사이 접촉 1건", "반대발 사건 누락", "검토용 유지"],
  ["high_confidence_four_stage_cycle", "모든 cycle QC 통과", "하나 이상 실패", "우선 학습에서 제외"],
  ["phase23_boundary_ground_truth_available", "항상 False", "—", "실측 경계로 주장 금지"],
];
method.getRange("A17:D23").format.borders = borders();
method.getRange("A17:D17").format = { fill: "#203A5F", font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center" };
method.getRange("A17:D23").format.wrapText = true;

method.getRange("A26:C26").values = [["사용 순서", "파일/열", "설명"]];
method.getRange("A27:C33").values = [
  [1, "참가자_분리", "split 또는 fold_5 고정"],
  [2, "조건_요약", "속도별 event 수와 QC 확인"],
  [3, "4단계_이벤트", "경계 출처와 cycle QC 확인"],
  [4, "검출_정확도", "알고리즘별 MAE·±10/20 ms 확인"],
  [5, "속도별_기준", "같은 속도에서만 q10–q90 비교"],
  [6, "사례", "strict/good/review/incomplete 사례 확인"],
  [7, "action guide", "학습·평가·보고 문구 준수"],
];
method.getRange("A26:C33").format.borders = borders();
method.getRange("A26:C26").format = { fill: "#203A5F", font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center" };
method.getRange("A26:C33").format.wrapText = true;
method.getRange("A1:A56").format.columnWidth = 28;
method.getRange("B1:B56").format.columnWidth = 42;
method.getRange("C1:D56").format.columnWidth = 38;
method.freezePanes.freezeRows(5);

workbook.recalculate();

const summaryCheck = await workbook.inspect({
  kind: "table",
  range: "요약!A1:L42",
  include: "values,formulas",
  tableMaxRows: 45,
  tableMaxCols: 12,
  maxChars: 12000,
});
const errorCheck = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",
  options: { useRegex: true, maxResults: 300 },
  summary: "final formula error scan",
});

await fs.mkdir(previewDir, { recursive: true });
const previewSpecs = [
  ["요약", "A1:L42"],
  ["참가자_분리", "A1:O20"],
  ["조건_요약", "A1:V24"],
  ["4단계_이벤트", "A1:Z24"],
  ["검출_정확도", "A1:P34"],
  ["속도별_기준", "A1:O42"],
  ["사례", "A1:R34"],
  ["방법_QC", "A1:H36"],
];
for (const [sheetName, range] of previewSpecs) {
  const preview = await workbook.render({ sheetName, range, scale: 1, format: "png" });
  const safe = sheetName.replace(/[^A-Za-z0-9가-힣_-]/g, "_");
  await fs.writeFile(path.join(previewDir, `${safe}.png`), new Uint8Array(await preview.arrayBuffer()));
}

await fs.mkdir(outputDir, { recursive: true });
const output = await SpreadsheetFile.exportXlsx(workbook);
const workbookPath = path.join(outputDir, "RunScope_King_event_timing_processed.xlsx");
await output.save(workbookPath);

console.log(JSON.stringify({
  workbookPath,
  summaryInspect: summaryCheck.ndjson,
  formulaErrors: errorCheck.ndjson,
  previews: previewSpecs.map(([sheetName]) => path.join(previewDir, `${sheetName}.png`)),
}, null, 2));
