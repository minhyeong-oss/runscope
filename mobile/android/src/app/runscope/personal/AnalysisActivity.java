package app.runscope.personal;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.webkit.*;
import android.widget.FrameLayout;

public final class AnalysisActivity extends Activity {
    private static final String HOME = "http://127.0.0.1:8765/";
    private WebView view;
    private ValueCallback<Uri[]> pending;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        view = new WebView(this);
        FrameLayout frame = new FrameLayout(this);
        frame.setOnApplyWindowInsetsListener((v, insets) -> {
            v.setPadding(insets.getSystemWindowInsetLeft(), insets.getSystemWindowInsetTop(),
                insets.getSystemWindowInsetRight(), insets.getSystemWindowInsetBottom());
            return insets;
        });
        frame.addView(view);
        setContentView(frame);
        view.getSettings().setJavaScriptEnabled(true);
        view.getSettings().setAllowFileAccess(false);
        view.getSettings().setCacheMode(WebSettings.LOAD_NO_CACHE);
        view.setWebViewClient(new WebViewClient() {
            @Override public boolean shouldOverrideUrlLoading(WebView w, WebResourceRequest req) {
                return !HOME.equals(req.getUrl().toString());
            }
            @Override public void onReceivedError(WebView w, WebResourceRequest req, WebResourceError e) {
                if (req.isForMainFrame() && !isFinishing())
                    new AlertDialog.Builder(AnalysisActivity.this).setTitle("분석 서버 연결")
                        .setMessage("Mac에서 분석 서버를 시작하고 Android USB 연결 명령을 실행하세요.")
                        .setPositiveButton("다시 연결", (dlg, which) -> view.loadUrl(HOME))
                        .setNegativeButton("닫기", null).show();
            }
        });
        view.setWebChromeClient(new WebChromeClient() {
            @Override public boolean onShowFileChooser(WebView w, ValueCallback<Uri[]> callback, FileChooserParams params) {
                if (pending != null) pending.onReceiveValue(null);
                pending = callback;
                Intent picker = new Intent(Intent.ACTION_OPEN_DOCUMENT);
                picker.addCategory(Intent.CATEGORY_OPENABLE);
                picker.setType("video/*");
                startActivityForResult(picker, 1);
                return true;
            }
        });
        view.loadUrl(HOME);
    }

    @Override protected void onActivityResult(int code, int result, Intent data) {
        super.onActivityResult(code,result,data);
        if (code != 1 || pending == null) return;
        Uri uri = result == RESULT_OK && data != null ? data.getData() : null;
        pending.onReceiveValue(uri != null && "content".equals(uri.getScheme()) ? new Uri[]{uri} : null);
        pending = null;
    }

    @Override protected void onDestroy() {
        if (pending != null) pending.onReceiveValue(null);
        view.destroy();
        super.onDestroy();
    }
}
