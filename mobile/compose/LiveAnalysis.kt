package app.runscope.mobile.ui

import android.content.Context
import android.graphics.BitmapFactory
import android.net.Uri
import android.util.Base64
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.horizontalScroll
import androidx.compose.ui.Alignment
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp
import androidx.compose.foundation.Image
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.util.UUID

private fun upload(context: Context, uri: Uri, speed: Double, key: String): JSONObject {
    val boundary = "run-" + UUID.randomUUID()
    val conn = URL("http://127.0.0.1:8765/analyze").openConnection() as HttpURLConnection
    try {
        conn.requestMethod = "POST"
        conn.doOutput = true
        conn.instanceFollowRedirects = false
        conn.connectTimeout = 10000
        conn.readTimeout = 420000
        conn.setChunkedStreamingMode(65536)
        conn.setRequestProperty("Content-Type", "multipart/form-data; boundary=$boundary")
        conn.setRequestProperty("X-RunScope-Key", key)
        conn.outputStream.buffered().use { out ->
            fun text(s: String) = out.write(s.toByteArray(Charsets.UTF_8))
            text("--$boundary\r\nContent-Disposition: form-data; name=\"speed\"\r\n\r\n$speed\r\n")
            text("--$boundary\r\nContent-Disposition: form-data; name=\"video\"; filename=\"clip\"\r\nContent-Type: application/octet-stream\r\n\r\n")
            val stream = context.contentResolver.openInputStream(uri) ?: throw IOException("영상을 열 수 없습니다.")
            stream.use { it.copyTo(out) }
            text("\r\n--$boundary--\r\n")
        }
        val code = conn.responseCode
        if (code == 413) throw IOException("300 MB 이하의 영상을 선택하세요.")
        if (code != 200) {
            val body = conn.errorStream?.bufferedReader()?.use { it.readText() }.orEmpty()
            throw IOException(runCatching { JSONObject(body).getString("error") }.getOrDefault("서버 응답 오류 ($code)"))
        }
        return conn.inputStream.bufferedReader().use { JSONObject(it.readText()) }
    } finally { conn.disconnect() }
}

private class MacPairing(context: Context) {
    private val prefs = context.getSharedPreferences("mac_pairing", Context.MODE_PRIVATE)
    private val alias = "RunScopeMacPairing"
    private fun secret(): javax.crypto.SecretKey {
        val store = java.security.KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
        (store.getKey(alias, null) as? javax.crypto.SecretKey)?.let { return it }
        val generator = javax.crypto.KeyGenerator.getInstance("AES", "AndroidKeyStore")
        generator.init(android.security.keystore.KeyGenParameterSpec.Builder(alias,
            android.security.keystore.KeyProperties.PURPOSE_ENCRYPT or android.security.keystore.KeyProperties.PURPOSE_DECRYPT)
            .setBlockModes("GCM").setEncryptionPaddings("NoPadding").build())
        return generator.generateKey()
    }
    fun read(): String = runCatching {
        val data = prefs.getString("code", null) ?: return ""
        val iv = prefs.getString("iv", null) ?: return ""
        val cipher = javax.crypto.Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(javax.crypto.Cipher.DECRYPT_MODE, secret(),
            javax.crypto.spec.GCMParameterSpec(128, Base64.decode(iv, Base64.NO_WRAP)))
        String(cipher.doFinal(Base64.decode(data, Base64.NO_WRAP)), Charsets.UTF_8)
    }.getOrDefault("")
    fun save(value: String) {
        val cipher = javax.crypto.Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(javax.crypto.Cipher.ENCRYPT_MODE, secret())
        prefs.edit().putString("code", Base64.encodeToString(cipher.doFinal(value.toByteArray()), Base64.NO_WRAP))
            .putString("iv", Base64.encodeToString(cipher.iv, Base64.NO_WRAP)).apply()
    }
    fun clear() = prefs.edit().clear().apply()
}

@Composable
internal fun AnalyzeVideoScreen(done: (JSONObject) -> Unit) {
    val context = LocalContext.current.applicationContext
    val scope = rememberCoroutineScope()
    var uri by remember { mutableStateOf<Uri?>(null) }
    var speed by rememberSaveable { mutableStateOf("") }
    val pairing = remember { MacPairing(context) }
    var saved by remember { mutableStateOf(pairing.read()) }
    var key by remember { mutableStateOf(saved) }
    var busy by remember { mutableStateOf(false) }
    var error by remember { mutableStateOf("") }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { value ->
        if (value != null) { uri = value; error = "" }
    }
    Page {
        Text("달리기 영상 분석", style = MaterialTheme.typography.headlineMedium)
        Text("측면 영상의 첫 15초를 연결된 Mac에서 분석합니다.")
        OutlinedButton(enabled = !busy, onClick = { picker.launch(arrayOf("video/*")) }) {
            Text(if (uri == null) "영상 선택" else "영상 선택됨 · 다시 선택")
        }
        OutlinedTextField(speed,{ speed=it },enabled=!busy,label={Text("트레드밀 속도 (km/h)")},singleLine=true)
        if (saved.isNotEmpty()) {
            Text("이 Mac 연결 기억됨")
            TextButton(enabled=!busy, onClick={pairing.clear(); saved=""; key=""}) { Text("Mac 연결 변경") }
        } else OutlinedTextField(key,{ key=it },enabled=!busy,label={Text("Mac 연결 코드")},singleLine=true,
            visualTransformation=PasswordVisualTransformation())
        Button(enabled=!busy && uri!=null && key.isNotBlank(), onClick={
            val value=speed.toDoubleOrNull()
            val source=uri
            if(value==null || !value.isFinite() || value<=0 || value>40) error="속도를 확인하세요."
            else if(source!=null) scope.launch {
                busy=true; error=""
                try {
                    val report = withContext(Dispatchers.IO) { upload(context,source,value,key.trim()) }
                    if (saved != key.trim()) runCatching { pairing.save(key.trim()) }
                    done(report)
                }
                catch(e: CancellationException){ throw e }
                catch(e: Exception){ error=e.localizedMessage ?: "Mac 연결을 확인하세요." }
                finally { busy=false }
            }
        }) { Text(if(busy) "분석 중…" else "분석하기") }
        if(busy) LinearProgressIndicator()
        if(error.isNotEmpty()) Text(error,color=MaterialTheme.colorScheme.error)
    }
}

private fun JSONArray.objects() = (0 until length()).map { getJSONObject(it) }

@Composable
internal fun LiveReportScreen(report: JSONObject) {
    val strides=remember(report){ report.getJSONArray("strides").objects() }
    val ranked=remember(strides){ strides.filterNot { it.isNull("set_score") } }
    val earliest=compareBy<JSONObject> { it.getJSONArray("scenes").getJSONObject(0).getInt("ms") }
    val lowest=ranked.minWithOrNull(compareBy<JSONObject> { it.getDouble("set_score") }.then(earliest))
    val best=strides.find { it.getString("id")==report.optString("best_id") }
    val minima=remember(report){
        strides.flatMap { s -> s.getJSONArray("scenes").objects().map { s to it } }
            .filterNot { it.second.isNull("scene_score") }.groupBy { it.second.getInt("stage") }
            .mapValues { (_, g) -> g.minWith(compareBy<Pair<JSONObject,JSONObject>> { it.second.getInt("scene_score") }
                .thenBy { it.second.getInt("ms") }) }
    }
    var index by rememberSaveable { mutableIntStateOf(strides.indexOf(best).coerceAtLeast(0)) }
    var phase by rememberSaveable { mutableIntStateOf(1) }
    var byPhase by rememberSaveable { mutableStateOf(false) }
    var overview by rememberSaveable { mutableStateOf(true) }
    val selected=strides[index.coerceIn(strides.indices)]
    val owner=if(byPhase) minima[phase]?.first else selected
    val scene=if(byPhase) minima[phase]?.second else selected.getJSONArray("scenes").objects().find { it.getInt("stage")==phase }
    val names=listOf("착지","제동","추진","회복")
    val groups = if (best == null || lowest == null) emptyList()
        else if (best === lowest) listOf("최고·최저 동일 보폭" to best)
        else listOf("최고점" to best, "최저점" to lowest)
    Page {
        Spacer(Modifier.height(8.dp))
        Text("러닝 동작 분석", style=MaterialTheme.typography.headlineMedium, fontWeight=FontWeight.Bold)
        Text("검출 ${strides.size}보폭   ·   비교 가능 ${ranked.size}세트",color=Muted,style=MaterialTheme.typography.bodyMedium)
        Spacer(Modifier.height(16.dp))
        if(groups.isNotEmpty()) {
            Surface(color=Color(0xFF142B37), shape=RoundedCornerShape(20.dp)) {
                Row(Modifier.fillMaxWidth().padding(18.dp),horizontalArrangement=Arrangement.spacedBy(20.dp)) {
                    groups.forEachIndexed { i,(title,stride) ->
                        Column(Modifier.weight(1f)) {
                            Text(title+" 보폭",color=Color(0xFFD3DEE2),style=MaterialTheme.typography.labelMedium)
                            Text(scoreText(stride,"set_score"),color=if(i==0) Color(0xFF93F0CC) else Color.White,
                                fontSize=35.sp,fontWeight=FontWeight.Bold)
                            Text(strideLabel(stride),color=Color(0xFFD3DEE2),style=MaterialTheme.typography.bodySmall)
                        }
                    }
                }
            }
        }
        Row(Modifier.fillMaxWidth().padding(vertical=12.dp),horizontalArrangement=Arrangement.spacedBy(8.dp)) {
            FilterChip(overview,{overview=true},{Text("최고·최저 비교")})
            FilterChip(!overview,{overview=false},{Text("보폭 탐색")})
        }
        if(overview) {
            if(groups.isEmpty()) Text("채점 가능한 완전한 보폭이 없습니다.")
            for ((title,stride) in groups) {
                Text(title+" 보폭",style=MaterialTheme.typography.titleLarge,fontWeight=FontWeight.Bold)
                Text(strideLabel(stride),color=Muted,style=MaterialTheme.typography.bodySmall)
                Spacer(Modifier.height(8.dp))
                for(item in stride.getJSONArray("scenes").objects()) NativeSceneCard(item,names[item.getInt("stage")-1])
            }
        } else {
            Row(horizontalArrangement=Arrangement.spacedBy(8.dp)) {
                FilterChip(!byPhase,{byPhase=false},{Text("보폭별")})
                FilterChip(byPhase,{byPhase=true},{Text("단계별 최저")})
            }
            if(!byPhase) Row(Modifier.fillMaxWidth(),horizontalArrangement=Arrangement.SpaceBetween,verticalAlignment=Alignment.CenterVertically) {
                OutlinedButton(enabled=index>0,onClick={index--}){Text("이전")}
                Text(strideLabel(selected))
                OutlinedButton(enabled=index<strides.lastIndex,onClick={index++}){Text("다음")}
            }
            Row(Modifier.horizontalScroll(rememberScrollState()),horizontalArrangement=Arrangement.spacedBy(6.dp)){
                names.forEachIndexed { i,name -> FilterChip(phase==i+1,{phase=i+1},{Text(name)}) }
            }
            if(byPhase && owner!=null) Text(strideLabel(owner),color=Muted)
            if(scene==null) Text("채점 가능한 장면이 없습니다.") else NativeSceneCard(scene,names[phase-1])
        }
        Text("점수는 세 동작 기준의 충족률입니다. 회복 시점은 참고값입니다.",color=Muted,style=MaterialTheme.typography.bodySmall)
    }
}

private fun strideLabel(s:JSONObject):String {
    val side=if(s.getString("side")=="left") "왼발" else "오른발"
    return "${s.getString("id")} · $side"
}

private fun scoreText(s:JSONObject, field:String):String {
    if(s.isNull(field)) return "채점 보류"
    return java.math.BigDecimal.valueOf(s.getDouble(field)).stripTrailingZeros().toPlainString()+"점"
}

@Composable
private fun NativeSceneCard(scene: JSONObject, name: String) {
    var expanded by remember(scene) { mutableStateOf(false) }
    val image=remember(scene){
        val bytes=Base64.decode(scene.getString("jpg"),Base64.DEFAULT)
        BitmapFactory.decodeByteArray(bytes,0,bytes.size).asImageBitmap()
    }
    Surface(modifier=Modifier.fillMaxWidth(),shape=RoundedCornerShape(18.dp),color=Color.White,
        border=androidx.compose.foundation.BorderStroke(1.dp,Color(0xFFDCE4E6))) {
        Column {
            Row(Modifier.fillMaxWidth().padding(horizontal=16.dp,vertical=12.dp),
                horizontalArrangement=Arrangement.SpaceBetween,verticalAlignment=Alignment.CenterVertically) {
                Text(name,style=MaterialTheme.typography.titleLarge,fontWeight=FontWeight.Bold)
                val ms=scene.getInt("ms")
                Text("F${scene.getInt("frame")} · ${"%.2f".format(ms/1000.0)}초",color=Muted,style=MaterialTheme.typography.labelMedium)
            }
            Box(Modifier.fillMaxWidth().background(Color(0xFF142B37)).clickable {expanded=true}) {
                Image(image,"$name 관절선 사진 확대",Modifier.fillMaxWidth().heightIn(max=280.dp)
                    .aspectRatio(image.width.toFloat()/image.height))
                Surface(Modifier.align(Alignment.TopEnd).padding(10.dp),shape=RoundedCornerShape(12.dp),color=Color(0xFF153746)) {
                    Text(scoreText(scene,"scene_score"),Modifier.padding(horizontal=11.dp,vertical=5.dp),
                        color=Color.White,style=MaterialTheme.typography.titleLarge,fontWeight=FontWeight.Bold)
                }
            }
            Column(Modifier.fillMaxWidth().padding(horizontal=14.dp,vertical=5.dp)) {
                scene.getJSONArray("checks").objects().forEachIndexed { i,check ->
                    val (mark,ink,status)=when(check.getString("state")){
                        "pass"->Triple("✓",Color(0xFF116448),"충족")
                        "review"->Triple("×",Color(0xFFAA3F2B),"미충족")
                        else->Triple("–",Muted,"판단 불가")
                    }
                    if(i>0) HorizontalDivider(color=Color(0xFFE7ECED))
                    Row(Modifier.padding(vertical=9.dp),horizontalArrangement=Arrangement.spacedBy(10.dp)) {
                        Surface(shape=RoundedCornerShape(8.dp),color=ink.copy(alpha=.10f)){
                            Text(mark,Modifier.padding(horizontal=7.dp,vertical=2.dp),color=ink,fontWeight=FontWeight.Bold)
                        }
                        Column {
                            Text(check.getString("title"),fontWeight=FontWeight.SemiBold,color=Ink,style=MaterialTheme.typography.bodyMedium)
                            Text("$status · ${check.getString("detail")}",color=Muted,style=MaterialTheme.typography.bodySmall)
                        }
                    }
                }
            }
        }
    }
    Spacer(Modifier.height(16.dp))
    if(expanded) Dialog(onDismissRequest={expanded=false}) {
        Surface(shape=RoundedCornerShape(16.dp)) { Column {
            Image(image,name,Modifier.fillMaxWidth())
            TextButton(onClick={expanded=false},modifier=Modifier.align(Alignment.End)){Text("닫기")}
        } }
    }
}
