import fs from "node:fs/promises";
import path from "node:path";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const baseDir = ".";
const derivedDir = path.join(baseDir, "work", "reznick_derived");
const outputDir = path.join(baseDir, "outputs");
const previewDir = path.join(baseDir, "work", "reznick_previews");
const fontFamily = "Arial";

function parseCsv(text) {
  const rows = []; let row = []; let field = ""; let quoted = false;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') { field += '"'; i += 1; }
      else if (ch === '"') quoted = false;
      else field += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ",") { row.push(field); field = ""; }
    else if (ch === "\n") { row.push(field.replace(/\r$/, "")); rows.push(row); row = []; field = ""; }
    else field += ch;
  }
  if (field.length || row.length) { row.push(field.replace(/\r$/, "")); rows.push(row); }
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
  const headers = parsed[0].map((value, index) => index === 0 ? value.replace(/^\uFEFF/, "") : value);
  const rows = parsed.slice(1).filter((r) => r.some((cell) => cell !== ""));
  return { headers, rows: rows.map((r) => headers.map((_, i) => coerce(r[i] ?? ""))) };
}

function colName(n) {
  let result = "";
  while (n > 0) { n -= 1; result = String.fromCharCode(65 + (n % 26)) + result; n = Math.floor(n / 26); }
  return result;
}

function styleTitle(sheet, title, note) {
  sheet.showGridLines = false;
  sheet.getRange("A2").values = [[title]];
  sheet.getRange("A2").format.font = { name: fontFamily, size: 15, bold: true, color: "#172033" };
  sheet.getRange("A3").values = [[note]];
  sheet.getRange("A3").format.font = { name: fontFamily, size: 9, italic: true, color: "#5B6475" };
  sheet.getRange("A3:AZ3").format.borders = { bottom: { style: "thin", color: "#BCC5D3" } };
}

function widthFor(header) {
  const h = header.toLowerCase();
  if (h.includes("reason") || h.includes("scope") || h.includes("conditions") || h.includes("aggregation") || h.includes("interpretation") || h.includes("how_to_use") || h.includes("split_rule")) return 40;
  if (h === "metric") return 32;
  if (h.includes("label") || h.includes("quality")) return 24;
  if (h.includes("event_id") || h.includes("method") || h.includes("source")) return 26;
  return Math.min(24, Math.max(11, header.length + 2));
}

function formatColumn(range, header) {
  const h = header.toLowerCase();
  if (h.includes("time_s") || h.endsWith("_s") || h.includes("duration_s")) range.format.numberFormat = "0.0000";
  else if (h.includes("_ms")) range.format.numberFormat = "0.0";
  else if (h.includes("pct")) range.format.numberFormat = "0.00";
  else if (h.includes("force_bw") || h.includes("consistency")) range.format.numberFormat = "0.0000";
  else if (h.includes("speed") || h.includes("median") || h.includes("q10") || h.includes("q90")) range.format.numberFormat = "0.000";
}

function writeDataSheet(workbook, { name, title, note, data, columns, tableName, freezeColumns = 3 }) {
  const sheet = workbook.worksheets.add(name);
  styleTitle(sheet, title, note);
  const selected = columns ?? data.headers;
  const indices = selected.map((h) => data.headers.indexOf(h));
  if (indices.some((i) => i < 0)) throw new Error(`Missing column in ${name}`);
  const body = data.rows.map((r) => indices.map((i) => r[i]));
  const matrix = [selected, ...body];
  const startRow = 5; const endRow = startRow + matrix.length - 1; const endCol = colName(selected.length);
  sheet.getRange(`A${startRow}:${endCol}${endRow}`).values = matrix;
  sheet.getRange(`A${startRow}:${endCol}${endRow}`).format.font = { name: fontFamily, size: 9, color: "#1F2937" };
  sheet.getRange(`A${startRow}:${endCol}${startRow}`).format = {
    fill: "#203A5F", font: { name: fontFamily, size: 9, bold: true, color: "#FFFFFF" },
    horizontalAlignment: "center", verticalAlignment: "center", wrapText: true, rowHeight: 36,
  };
  selected.forEach((header, index) => {
    const col = colName(index + 1); const range = sheet.getRange(`${col}${startRow + 1}:${col}${endRow}`);
    range.format.columnWidth = widthFor(header); formatColumn(range, header);
  });
  sheet.getRange(`A${startRow}:${endCol}${endRow}`).format.borders = { insideHorizontal: { style: "thin", color: "#E4E9F0" } };
  sheet.freezePanes.freezeRows(startRow); sheet.freezePanes.freezeColumns(freezeColumns);
  sheet.tables.add(`A${startRow}:${endCol}${endRow}`, true, tableName).showFilterButton = true;
  return { sheet, selected, startRow, endRow };
}

function addStatus(result, header, rules) {
  const index = result.selected.indexOf(header); if (index < 0) return;
  const col = colName(index + 1); const range = result.sheet.getRange(`${col}${result.startRow + 1}:${col}${result.endRow}`);
  for (const rule of rules) range.conditionalFormats.add("containsText", { text: rule.text, format: { fill: rule.fill, font: { color: rule.color, bold: rule.bold ?? false } } });
}

const summaryData = JSON.parse(await fs.readFile(path.join(derivedDir, "summary.json"), "utf8"));
const subjects = await loadCsv("subject_manifest.csv");
const conditions = await loadCsv("condition_summary.csv");
const events = await loadCsv("phase_events.csv");
const validation = await loadCsv("streaming_validation.csv");
const references = await loadCsv("reference_metrics.csv");
const cases = await loadCsv("case_examples.csv");

const workbook = Workbook.create();
const summary = workbook.worksheets.add("요약");
summary.getRange("A1:L48").format.font = { name: fontFamily, size: 9, color: "#1F2937" };
styleTitle(summary, "RunScope 5번째 데이터 처리 결과", "Reznick 10명 달리기에서 1000 Hz force plate로 4단계를 분리했습니다.");
summary.tabColor = "#203A5F";
const cards = [
  ["A5:B6", "참가자", summaryData.subjects, "명"], ["D5:E6", "Normalized 인벤토리", summaryData.normalized_stride_inventory, "stride"],
  ["G5:H6", "Streaming 사건", summaryData.streaming_phase_events, "건"], ["J5:K6", "4단계 완전", summaryData.four_stage_complete, "건"],
  ["A8:B9", "자동 통과", summaryData.good_extraction, "good"], ["D8:E9", "검토 필요", summaryData.review_required, "review"],
  ["G8:H9", "HS ±10 ms", summaryData.strict_good_10ms, "건"], ["J8:K9", "고정 분할", "6 / 2 / 2", "train/val/test"],
];
for (const [address, label, value, note] of cards) {
  const start = address.split(":")[0]; const m = start.match(/([A-Z]+)(\d+)/); const col = m[1]; const row = Number(m[2]);
  const next = colName(col.charCodeAt(0) - 64 + 1);
  summary.getRange(address).format = { fill: "#EDF3FA", borders: { preset: "outside", style: "thin", color: "#A9B8CC" } };
  summary.getRange(`${col}${row}`).values = [[label]]; summary.getRange(`${col}${row}`).format.font = { name: fontFamily, size: 9, bold: true, color: "#365B84" };
  summary.getRange(`${col}${row + 1}`).values = [[value]]; summary.getRange(`${col}${row + 1}`).format.font = { name: fontFamily, size: 14, bold: true, color: "#172033" };
  summary.getRange(`${next}${row + 1}`).values = [[note]]; summary.getRange(`${next}${row + 1}`).format.font = { name: fontFamily, size: 8, color: "#5B6475" };
}
summary.getRange("A12:F12").values = [["단계", "시작", "끝", "신호", "원자료 근거", "실행"]];
summary.getRange("A13:F16").values = [
  ["1 Initial contact", "source HS", "점 사건", "events LHS/RHS", "100 Hz", "stride 기준점"],
  ["2 Braking", "20 N IC", "AP +→−", "force y", "1000 Hz", "충격 흡수 구간"],
  ["3 Propulsion", "AP +→−", "20 N TO", "force y/z", "1000 Hz", "밀어내기 구간"],
  ["4 Recovery", "20 N TO", "다음 같은 발 HS", "force + events", "혼합", "공중 회수 구간"],
];
summary.getRange("A12:F16").format.borders = { insideHorizontal: { style: "thin", color: "#D6DEE8" }, top: { style: "thin", color: "#A9B8CC" }, bottom: { style: "thin", color: "#A9B8CC" }, left: { style: "thin", color: "#A9B8CC" }, right: { style: "thin", color: "#A9B8CC" } };
summary.getRange("A12:F12").format = { fill: "#203A5F", font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center" };
summary.getRange("A19:C19").values = [["판정", "규칙", "뜻"]];
summary.getRange("A20:C21").values = [
  ["good_extraction_case", "접촉·다음 HS·AP 일관성·정렬 40 ms 통과", "자동 경계 사용 가능"],
  ["review_required", "하나 이상 실패", "수동 검토 또는 제외; bad form 아님"],
];
summary.getRange("A19:C21").format.borders = { insideHorizontal: { style: "thin", color: "#D6DEE8" }, top: { style: "thin", color: "#A9B8CC" }, bottom: { style: "thin", color: "#A9B8CC" }, left: { style: "thin", color: "#A9B8CC" }, right: { style: "thin", color: "#A9B8CC" } };
summary.getRange("A19:C19").format = { fill: "#203A5F", font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center" };
summary.getRange("A24:C24").values = [["행동강령", "이유", "실행"]];
summary.getRange("A25:C30").values = [
  ["참가자 단위 분리", "stride 누수 방지", "fixed_split 또는 outer_lopo_fold"],
  ["good만 기본 학습", "경계 QC 확보", "extraction_quality 필터"],
  ["review≠bad form", "신호 QC 라벨", "자세 라벨로 사용 금지"],
  ["속도별 비교", "속도 효과 큼", "condition_code 층화"],
  ["q10–q90 탐색용", "10명 표본", "진단 기준 사용 금지"],
  ["force N→BW", "논문 Table 2/3", "N/(kg×9.81)"],
];
summary.getRange("A24:C30").format.borders = { insideHorizontal: { style: "thin", color: "#D6DEE8" }, top: { style: "thin", color: "#A9B8CC" }, bottom: { style: "thin", color: "#A9B8CC" }, left: { style: "thin", color: "#A9B8CC" }, right: { style: "thin", color: "#A9B8CC" } };
summary.getRange("A24:C24").format = { fill: "#203A5F", font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center" };
summary.getRange("A33:C36").values = [
  ["출처", "주소", "비고"],
  ["Dataset", "https://doi.org/10.6084/m9.figshare.c.5175254.v1", "CC0"],
  ["Paper", "https://doi.org/10.1038/s41597-021-01057-9", "10명 able-bodied"],
  ["Primary phase source", "Streaming.mat", "1000 Hz force plate"],
];
summary.getRange("A33:C36").format.borders = { insideHorizontal: { style: "thin", color: "#D6DEE8" }, top: { style: "thin", color: "#A9B8CC" }, bottom: { style: "thin", color: "#A9B8CC" }, left: { style: "thin", color: "#A9B8CC" }, right: { style: "thin", color: "#A9B8CC" } };
summary.getRange("A33:C33").format = { fill: "#203A5F", font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center" };
summary.getRange("A1:L48").format.columnWidth = 18; summary.getRange("A1:A48").format.columnWidth = 24; summary.getRange("B1:C48").format.columnWidth = 32;

const subjectSheet = writeDataSheet(workbook, { name: "참가자_분리", title: "참가자 split / fold", note: "동일 참가자의 모든 속도와 stride는 동일 split에 유지합니다.", data: subjects, tableName: "ReznickSubjects", freezeColumns: 4 });
addStatus(subjectSheet, "fixed_split", [{ text: "train", fill: "#E5F3EA", color: "#17613A" }, { text: "validation", fill: "#FFF1CC", color: "#7A4E00" }, { text: "test", fill: "#E8E6F6", color: "#4D3D8F" }]);
const conditionSheet = writeDataSheet(workbook, { name: "조건_요약", title: "참가자 × 조건 요약", note: "Normalized는 인벤토리, 실제 4단계는 Streaming force plate에서 추출했습니다.", data: conditions, tableName: "ReznickConditions", freezeColumns: 4 });

const eventColumns = [
  "event_id", "subject_id", "fixed_split", "condition_code", "nominal_speed_m_s", "side",
  "source_hs_frame_100hz", "stage1_initial_contact_sample_1000hz", "force_20n_ic_sample_1000hz",
  "stage2_braking_start_s", "stage3_propulsion_start_s", "stage4_recovery_start_s", "next_initial_contact_s",
  "braking_duration_s", "propulsion_duration_s", "recovery_duration_s", "stride_duration_s", "stance_duration_s",
  "phase23_boundary_pct_stance", "ap_sign_consistency", "four_stage_complete", "extraction_quality",
  "extraction_qc_reason", "peak_vertical_force_bw", "peak_braking_force_bw", "peak_propulsion_force_bw",
  "knee_flexion_ic_deg", "max_knee_flexion_stance_deg", "max_knee_flexion_recovery_deg", "outer_lopo_fold",
];
const eventSheet = writeDataSheet(workbook, { name: "4단계_이벤트", title: "달리기 4단계 사건", note: "good/review는 경계 추출 품질이며 사람의 러닝폼 평가가 아닙니다.", data: events, columns: eventColumns, tableName: "ReznickPhaseEvents", freezeColumns: 5 });
addStatus(eventSheet, "extraction_quality", [{ text: "good_extraction_case", fill: "#E5F3EA", color: "#17613A", bold: true }, { text: "review_required", fill: "#FDE8E7", color: "#A61B1B", bold: true }]);

const validationSheet = writeDataSheet(workbook, { name: "스트리밍_검증", title: "source HS와 20 N force IC 정렬", note: "±10/20 ms 등급은 정렬 정확도이며 자세 등급이 아닙니다.", data: validation, tableName: "ReznickValidation", freezeColumns: 4 });
addStatus(validationSheet, "alignment_class", [{ text: "strict_good", fill: "#E5F3EA", color: "#17613A" }, { text: "good_20ms", fill: "#EDF3FA", color: "#365B84" }, { text: "review", fill: "#FDE8E7", color: "#A61B1B" }]);
const referenceSheet = writeDataSheet(workbook, { name: "속도별_기준", title: "속도별 participant-level 탐색 기준", note: "q10–q90은 탐색용이며 임상 정상범위나 good/bad 기준이 아닙니다.", data: references, tableName: "ReznickReferences", freezeColumns: 4 });
const caseSheet = writeDataSheet(workbook, { name: "사례", title: "자동 통과 / 검토 사례", note: "파이프라인 회귀 시험과 수동 검토 예시입니다.", data: cases, tableName: "ReznickCases", freezeColumns: 3 });
addStatus(caseSheet, "case_label", [{ text: "good_extraction_case", fill: "#E5F3EA", color: "#17613A" }, { text: "review_required", fill: "#FDE8E7", color: "#A61B1B" }]);

const method = workbook.worksheets.add("방법_QC"); styleTitle(method, "방법·QC·출처", "원본 파일은 수정하지 않았고 파생 CSV와 통합 문서만 생성했습니다.");
method.getRange("A5:C5").values = [["항목", "값", "행동"]];
method.getRange("A6:C14").values = [
  ["Primary phase source", "Streaming.mat 1000 Hz force", "4단계 경계에 사용"],
  ["Normalized.mat", `${summaryData.normalized_stride_inventory} stride`, "조건 인벤토리로 사용"],
  ["Initial contact", "source LHS/RHS + 20 N 확인", "정렬 오차 기록"],
  ["2→3 경계", "AP force +→−", "부호 일관성 ≥0.65"],
  ["Toe-off", "-Fz ≤20 N", "4단계 시작"],
  ["good 기준", "완전 cycle + 정렬 ≤40 ms", "기본 학습 후보"],
  ["review 기준", "하나 이상 실패", "수동 검토/제외"],
  ["force 단위", "N", "BW=N/(kg×9.81)"],
  ["원자료 QC", "저자 8.3% treadmill stride 제거", "bad form으로 해석 금지"],
];
method.getRange("A17:C17").values = [["분리", "참가자", "목적"]];
method.getRange("A18:C20").values = [["train", "AB01 AB02 AB03 AB05 AB06 AB09", "학습"], ["validation", "AB07 AB08", "튜닝"], ["test", "AB04 AB10", "최종 평가"]];
method.getRange("A23:C23").values = [["출처", "주소", "라이선스"]];
method.getRange("A24:C25").values = [["Dataset", "https://doi.org/10.6084/m9.figshare.c.5175254.v1", "CC0"], ["Paper", "https://doi.org/10.1038/s41597-021-01057-9", "CC BY 4.0"]];
for (const range of ["A5:C14", "A17:C20", "A23:C25"]) method.getRange(range).format.borders = { insideHorizontal: { style: "thin", color: "#D6DEE8" }, top: { style: "thin", color: "#A9B8CC" }, bottom: { style: "thin", color: "#A9B8CC" }, left: { style: "thin", color: "#A9B8CC" }, right: { style: "thin", color: "#A9B8CC" } };
for (const range of ["A5:C5", "A17:C17", "A23:C23"]) method.getRange(range).format = { fill: "#203A5F", font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center" };
method.getRange("A1:C30").format.font = { name: fontFamily, size: 9, color: "#1F2937" }; method.getRange("A1:A30").format.columnWidth = 28; method.getRange("B1:C30").format.columnWidth = 42; method.getRange("A5:C25").format.wrapText = true; method.freezePanes.freezeRows(5);

workbook.recalculate();
const summaryCheck = await workbook.inspect({ kind: "table", range: "요약!A1:L38", include: "values,formulas", tableMaxRows: 40, tableMaxCols: 12, maxChars: 14000 });
const errorCheck = await workbook.inspect({ kind: "match", searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!", options: { useRegex: true, maxResults: 300 }, summary: "formula error scan" });
await fs.mkdir(previewDir, { recursive: true });
const previews = [["요약", "A1:L38"], ["참가자_분리", "A1:P18"], ["조건_요약", "A1:N24"], ["4단계_이벤트", "A1:AD24"], ["스트리밍_검증", "A1:L24"], ["속도별_기준", "A1:J28"], ["사례", "A1:J24"], ["방법_QC", "A1:C27"]];
for (const [sheetName, range] of previews) {
  const png = await workbook.render({ sheetName, range, scale: 1, format: "png" });
  await fs.writeFile(path.join(previewDir, `${sheetName}.png`), new Uint8Array(await png.arrayBuffer()));
}
await fs.mkdir(outputDir, { recursive: true });
const output = await SpreadsheetFile.exportXlsx(workbook);
const workbookPath = path.join(outputDir, "RunScope_Reznick_continuous_locomotion_processed.xlsx");
await output.save(workbookPath);
console.log(JSON.stringify({ workbookPath, summaryInspect: summaryCheck.ndjson, formulaErrors: errorCheck.ndjson, previews: previews.map(([name]) => path.join(previewDir, `${name}.png`)) }, null, 2));
