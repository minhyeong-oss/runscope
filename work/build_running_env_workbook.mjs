import fs from "node:fs/promises";
import path from "node:path";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const baseDir = ".";
const derivedDir = path.join(baseDir, "work", "running_env_derived");
const outputDir = path.join(baseDir, "outputs");
const previewDir = path.join(baseDir, "work", "running_env_previews");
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

function lightBorders() {
  return {
    insideHorizontal: { style: "thin", color: "#E1E6EE" },
    top: { style: "thin", color: "#A9B8CC" },
    bottom: { style: "thin", color: "#A9B8CC" },
    left: { style: "thin", color: "#A9B8CC" },
    right: { style: "thin", color: "#A9B8CC" },
  };
}

function widthFor(header, values) {
  const lower = header.toLowerCase();
  if (lower.includes("path") || lower.includes("reason") || lower.includes("limitation") || lower.includes("recommended")) return 38;
  if (lower.includes("dataset") || lower.includes("source") || lower.includes("role") || lower.includes("rule")) return 30;
  if (lower.includes("event_id") || lower.includes("file_id") || lower.includes("condition_key")) return 28;
  const lengths = values.slice(0, 250).map((value) => (value == null ? 0 : String(value).length));
  return Math.min(25, Math.max(10, Math.max(header.length, ...lengths, 8) + 2));
}

function formatColumn(range, header) {
  const lower = header.toLowerCase();
  if (lower.includes("time_s") || lower.endsWith("duration_s") || lower.includes("delta_time_s")) {
    range.format.numberFormat = "0.0000";
  } else if (lower.includes("_ms")) {
    range.format.numberFormat = "0.0";
  } else if (lower.includes("pct") || lower.includes("percent")) {
    range.format.numberFormat = "0.00";
  } else if (lower.includes("speed_m_s") || lower.includes("sampling_rate") || lower.includes("grf") || lower.includes("impulse") || lower.includes("mean") || lower.includes("std") || lower.includes("median") || lower.includes("q10") || lower.includes("q90")) {
    range.format.numberFormat = "0.000";
  } else if (lower.includes("count") || lower.includes("number") || lower.includes("frame") || lower.includes("rows") || lower.includes("files") || lower.includes("fold") || lower.startsWith("n_")) {
    range.format.numberFormat = "#,##0";
  }
}

function styleTitle(sheet, title, note) {
  sheet.showGridLines = false;
  sheet.getRange("A2").values = [[title]];
  sheet.getRange("A2").format.font = { name: fontFamily, size: 14, bold: true, color: "#172033" };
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
  const target = sheet.getRange(`A${startRow}:${endCol}${endRow}`);
  target.values = matrix;
  target.format.font = { name: fontFamily, size: 10, color: "#1F2937" };
  target.format.verticalAlignment = "center";
  sheet.getRange(`A${startRow}:${endCol}${startRow}`).format = {
    fill: "#203A5F",
    font: { name: fontFamily, size: 10, bold: true, color: "#FFFFFF" },
    horizontalAlignment: "center",
    verticalAlignment: "center",
    wrapText: true,
    borders: { bottom: { style: "medium", color: "#172033" } },
    rowHeight: 34,
  };
  sheet.getRange(`A${startRow}:${endCol}${endRow}`).format.borders = {
    insideHorizontal: { style: "thin", color: "#E4E9F0" },
  };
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
const environment = await loadCsv("environment_summary.csv");
const subjects = await loadCsv("subject_manifest.csv");
const conditions = await loadCsv("condition_summary.csv");
const events = await loadCsv("phase_events.csv");
const references = await loadCsv("reference_metrics.csv");
const cases = await loadCsv("case_examples.csv");

const workbook = Workbook.create();
const summary = workbook.worksheets.add("요약");
styleTitle(summary, "RunScope 7번째 데이터 처리 결과", "힘판 환경의 1~3단계 정답과 부분 회수, 무힘판 환경의 domain-shift 역할을 구분했습니다.");
summary.tabColor = "#203A5F";
summary.getRange("A1:L52").format.font = { name: fontFamily, size: 10, color: "#1F2937" };
summary.getRange("A1:L52").format.verticalAlignment = "center";

const cards = [
  ["A5:B6", "참가자", summaryData.participants, "명"],
  ["D5:E6", "원본 CSV", summaryData.csv_files, "개"],
  ["G5:H6", "힘판 window", summaryData.force_ground_truth_windows, "건"],
  ["J5:K6", "clean window", summaryData.good_extraction_windows, "건"],
  ["A8:B9", "review", summaryData.review_windows, "pre-window overlap"],
  ["D8:E9", "완전 회수", summaryData.complete_phase4_windows, "건"],
  ["G8:H9", "고정 분할", "11 / 2 / 2", "train / val / test"],
  ["J8:K9", "이용 상태", "LICENSE_HOLD", "license 미기재"],
];
for (const [address, label, value, note] of cards) {
  const [start] = address.split(":");
  const match = start.match(/([A-Z]+)(\d+)/);
  const col = match[1];
  const row = Number(match[2]);
  const noteCol = columnName(col.charCodeAt(0) - 63);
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

summary.getRange("A12:G12").values = [["단계", "시작", "끝", "원자료", "정답 범위", "주요 열", "사용 규칙"]];
summary.getRange("A13:G16").values = [
  ["1 착지", "IC", "점 사건", "20 N 힘판 분할 후 v_grf>0", "TM_FP·OG_FP", "stage1_landing_event_s", "native event"],
  ["2 제동", "IC", "AP-GRF 전환", "AP-GRF 음수", "TM_FP·OG_FP", "stage2_braking_*", "native boundary"],
  ["3 추진", "AP-GRF 전환", "TO", "AP-GRF 양수", "TM_FP·OG_FP", "stage3_propulsion_*", "native boundary"],
  ["4 부분 회수", "TO", "파일 끝", "고정 post-TO padding", "완전 회수 아님", "stage4_partial_*", "다음 같은 발 IC로 쓰지 않음"],
];
summary.getRange("A12:G16").format.borders = lightBorders();
summary.getRange("A12:G12").format = { fill: "#203A5F", font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center" };
summary.getRange("A12:G16").format.wrapText = true;

summary.getRange("A19:M19").values = [[...environment.headers]];
summary.getRange("A20:M23").values = environment.rows;
summary.getRange("A19:M23").format.borders = lightBorders();
summary.getRange("A19:M19").format = { fill: "#203A5F", font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center", wrapText: true };
summary.getRange("A20:M23").format.font = { name: fontFamily, size: 9, color: "#1F2937" };

summary.getRange("A26:C26").values = [["행동", "이유", "실행"]];
summary.getRange("A27:C33").values = [
  ["LOPO를 우선 사용", "15명이고 환경이 참가자 안에 반복", "outer_lopo_fold로 참가자 전체 hold-out"],
  ["OG/OUT을 정답 세트와 분리", "force plate 없음", "domain-shift inference 전용"],
  ["회수를 부분 관측으로 표시", "다음 같은 발 IC 없음", "stage4_complete=False 유지"],
  ["review 37건 분리", "pre-window에 이전 contact 겹침", "clean-window 학습에서 제외 또는 검토"],
  ["speed group 내 비교", "환경·속도에 따라 힘과 stance 변화", "setting과 speed_group 동시 사용"],
  ["good/bad 자세 판정 금지", "QC는 파일·이벤트 추출만 평가", "qc_label 의미 유지"],
  ["상용 재사용 보류", "Zenodo License 항목 비어 있음", "저자·저장소 확인 전 LICENSE_HOLD"],
];
summary.getRange("A26:C33").format.borders = lightBorders();
summary.getRange("A26:C26").format = { fill: "#203A5F", font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center" };
summary.getRange("A26:C33").format.wrapText = true;

summary.getRange("A36:C36").values = [["출처·무결성", "값", "상태"]];
summary.getRange("A37:C41").values = [
  ["Zenodo", "https://zenodo.org/records/16541185", "version 0.1"],
  ["논문", "https://doi.org/10.1371/journal.pone.0330042", "PLOS ONE 2025"],
  ["공식 ZIP MD5", summaryData.archive_expected_md5, "ZIP 부재로 직접 재검증 못함"],
  ["License", "Zenodo 필드 미기재", "LICENSE_HOLD"],
  ["현재 원본", "압축 해제 폴더, 10,047 CSV", "원본 CSV 수정 안 함"],
];
summary.getRange("A36:C41").format.borders = lightBorders();
summary.getRange("A36:C36").format = { fill: "#203A5F", font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center" };
summary.getRange("A36:C41").format.wrapText = true;
summary.getRange("A1:A52").format.columnWidth = 24;
summary.getRange("B1:B52").format.columnWidth = 34;
summary.getRange("C1:C52").format.columnWidth = 38;
summary.getRange("D1:M52").format.columnWidth = 18;

const subjectSheet = writeDataSheet(workbook, {
  name: "참가자_분리",
  title: "참가자 split과 LOPO fold",
  note: "권장은 outer_lopo_fold입니다. 고정 11/2/2 split은 간단한 재현 실험용입니다.",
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
  name: "환경_조건",
  title: "참가자 × 환경 × 조건 요약",
  note: "TM_FP는 speed·cadence, 다른 환경은 session 단위로 요약했습니다.",
  data: conditions,
  tableName: "ConditionSummaryTable",
  freezeColumns: 4,
});

const eventColumns = [
  "event_id", "subject_id", "setting", "median_speed_m_s", "speed_condition", "cadence_condition", "session",
  "split", "qc_label", "qc_reason", "eligible_for_primary_reference", "contact_block_count",
  "preceding_contact_overlap", "stage1_landing_event_s", "stage2_braking_end_s", "stage3_propulsion_end_s",
  "phase23_boundary_pct_stance", "stance_duration_s", "stage4_partial_recovery_observed_s",
  "stage4_complete_recovery_available", "peak_braking_grf_bw", "peak_propulsion_grf_bw",
  "peak_vertical_grf_bw", "braking_impulse_bw_s", "propulsion_impulse_bw_s",
  "phase23_boundary_source", "stage4_limitation", "relative_path",
];
const eventSheet = writeDataSheet(workbook, {
  name: "4단계_이벤트",
  title: "Force 기반 1~3단계와 부분 회수",
  note: "TM_FP·OG_FP만 포함합니다. phase 4는 파일 끝까지의 부분 관측이며 완전 회수가 아닙니다.",
  data: events,
  columns: eventColumns,
  tableName: "PhaseEventsTable",
  freezeColumns: 4,
});
addStatusFormatting(eventSheet, "qc_label", [
  { text: "good_extraction_case", fill: "#E5F3EA", color: "#17613A", bold: true },
  { text: "review_required", fill: "#FDE8E7", color: "#A61B1B", bold: true },
]);
const referenceSheet = writeDataSheet(workbook, {
  name: "속도별_기준",
  title: "Setting·speed별 participant-level 탐색 기준",
  note: "각 참가자의 stride 중앙값을 먼저 계산한 뒤 q10·median·q90을 집계했습니다.",
  data: references,
  tableName: "ReferenceMetricsTable",
  freezeColumns: 4,
});

const method = workbook.worksheets.add("사례_방법");
styleTitle(method, "사례와 처리 규칙", "review는 러닝 자세가 아니라 입력 window와 이벤트 추출 QC입니다.");
method.getRange("A1:M78").format.font = { name: fontFamily, size: 10, color: "#1F2937" };
method.getRange("A5:L5").values = [cases.headers];
method.getRange(`A6:L${5 + cases.rows.length}`).values = cases.rows;
method.getRange(`A5:L${5 + cases.rows.length}`).format.borders = { insideHorizontal: { style: "thin", color: "#E4E9F0" } };
method.getRange("A5:L5").format = { fill: "#203A5F", font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center", wrapText: true, rowHeight: 34 };
cases.headers.forEach((header, index) => {
  const col = columnName(index + 1);
  const range = method.getRange(`${col}6:${col}${5 + cases.rows.length}`);
  range.format.columnWidth = widthFor(header, cases.rows.map((row) => row[index]));
  formatColumn(range, header);
});
method.getRange(`A6:A${5 + cases.rows.length}`).conditionalFormats.add("containsText", {
  text: "good_extraction_case",
  format: { fill: "#E5F3EA", font: { color: "#17613A", bold: true } },
});
method.getRange(`A6:A${5 + cases.rows.length}`).conditionalFormats.add("containsText", {
  text: "review",
  format: { fill: "#FDE8E7", font: { color: "#A61B1B", bold: true } },
});
const methodStart = 8 + cases.rows.length;
method.getRange(`A${methodStart}:D${methodStart}`).values = [["구분", "원자료", "가공", "행동"]];
method.getRange(`A${methodStart + 1}:D${methodStart + 7}`).values = [
  ["IC/TO", "20 N force 기준으로 stance 분할", "zeroed normalized v_grf 시작/종료", "native event로 사용"],
  ["제동→추진", "AP-GRF", "부호 위반이 가장 작은 음→비음 경계", "phase 2/3 경계로 사용"],
  ["회수", "TO 뒤 약 29 frame", "파일 끝까지 부분 구간", "완전 회수로 사용 금지"],
  ["review", "pre-window에 이전 contact", "마지막 block을 목표 stance로 선택", "clean 학습에서 제외 또는 검토"],
  ["OG/OUT", "IMU·speed만 있음", "phase label 생성 안 함", "domain-shift inference 전용"],
  ["분할", "15명, OUT은 5명", "LOPO + 고정 11/2/2", "참가자 누수 금지"],
  ["License", "Zenodo 필드 비어 있음", "LICENSE_HOLD", "상용·재배포 전 확인"],
];
method.getRange(`A${methodStart}:D${methodStart + 7}`).format.borders = lightBorders();
method.getRange(`A${methodStart}:D${methodStart}`).format = { fill: "#203A5F", font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center" };
method.getRange(`A${methodStart}:D${methodStart + 7}`).format.wrapText = true;
method.getRange("A1:A78").format.columnWidth = 30;
method.getRange("B1:D78").format.columnWidth = 36;
method.freezePanes.freezeRows(5);

workbook.recalculate();

const summaryCheck = await workbook.inspect({
  kind: "table",
  range: "요약!A1:M42",
  include: "values,formulas",
  tableMaxRows: 45,
  tableMaxCols: 13,
  maxChars: 14000,
});
const errorCheck = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",
  options: { useRegex: true, maxResults: 300 },
  summary: "final formula error scan",
});

await fs.mkdir(previewDir, { recursive: true });
const previewSpecs = [
  ["요약", "A1:M42"],
  ["참가자_분리", "A1:T22"],
  ["환경_조건", "A1:R24"],
  ["4단계_이벤트", "A1:AB24"],
  ["속도별_기준", "A1:N30"],
  ["사례_방법", `A1:L${methodStart + 8}`],
];
for (const [sheetName, range] of previewSpecs) {
  const preview = await workbook.render({ sheetName, range, scale: 1, format: "png" });
  const safe = sheetName.replace(/[^A-Za-z0-9가-힣_-]/g, "_");
  await fs.writeFile(path.join(previewDir, `${safe}.png`), new Uint8Array(await preview.arrayBuffer()));
}

await fs.mkdir(outputDir, { recursive: true });
const output = await SpreadsheetFile.exportXlsx(workbook);
const workbookPath = path.join(outputDir, "RunScope_Baker_environment_processed.xlsx");
await output.save(workbookPath);

console.log(JSON.stringify({
  workbookPath,
  summaryInspect: summaryCheck.ndjson,
  formulaErrors: errorCheck.ndjson,
  previews: previewSpecs.map(([sheetName]) => path.join(previewDir, `${sheetName}.png`)),
}, null, 2));
