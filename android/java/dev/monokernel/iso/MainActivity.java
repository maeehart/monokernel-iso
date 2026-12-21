package dev.monokernel.iso;

import android.app.Activity;
import android.graphics.Color;
import android.graphics.Insets;
import android.graphics.Typeface;
import android.opengl.GLSurfaceView;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.util.TypedValue;
import android.view.Display;
import android.view.DisplayCutout;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.Surface;
import android.view.View;
import android.view.WindowInsets;
import android.view.WindowInsetsController;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.TextView;

import javax.microedition.khronos.egl.EGLConfig;
import javax.microedition.khronos.opengles.GL10;

public class MainActivity extends Activity {
    static {
        System.loadLibrary("monokernel_iso");
    }

    private static final int CHIP_BG_OFF   = Color.argb(170, 24, 38, 56);
    private static final int CHIP_BG_ON    = Color.argb(200, 24, 108, 128);
    private static final int CHIP_BG_WARN  = Color.argb(210, 160, 96, 20);
    private static final int CHIP_BG_PLAIN = Color.argb(175, 28, 56, 82);

    private static native void nativeInit();
    private static native void nativeResize(int width, int height);
    private static native void nativeDraw();
    private static native void nativeOrbit(float dYaw, float dPitch);
    private static native void nativeZoom(float factor);
    private static native void nativePan(float dRight, float dForward);
    private static native void nativeTap(float nx, float ny);
    private static native void nativeToggleMode();
    private static native void nativeToggleAutoOrbit();
    private static native void nativeTogglePath();
    private static native void nativeToggleLights();
    private static native void nativeToggleTop4();
    private static native void nativeToggleShadows();
    private static native void nativeEndTurn();
    private static native void nativeResetTactical();
    private static native void nativeRunBench();
    private static native int nativeGetUiState();
    private static native String nativeGetHudText();

    private GLSurfaceView glView;
    private TextView hudText;
    private Button pathBtn, lgtBtn, tierBtn, shdBtn, modeBtn, orbitBtn, turnBtn;
    private final Handler uiHandler = new Handler(Looper.getMainLooper());
    private int viewW = 1, viewH = 1;

    private float lastX, lastY, startX, startY, lastSpan, lastMidX, lastMidY;
    private boolean moved = false;
    private boolean twoFinger = false;

    private final Runnable hudTick = new Runnable() {
        @Override public void run() {
            if (hudText != null) {
                hudText.setText(nativeGetHudText());
            }
            refreshChips();
            uiHandler.postDelayed(this, 500);
        }
    };

    private void refreshChips() {
        if (pathBtn == null) return;
        int st = nativeGetUiState();
        boolean isAct    = (st & 1) != 0;
        boolean is48L    = (st & 2) != 0;
        boolean isG4     = (st & 4) != 0;
        boolean isOrbit  = (st & 8) != 0;
        int path         = (st >> 4) & 0xF;
        boolean isShd    = (st & 256) != 0;
        boolean isTacEnd = (st & 512) != 0;

        String pathLbl = "FWD";
        if (path == 1) pathLbl = "PLS";
        else if (path == 2) pathLbl = "PLS+";
        else if (path == 3) pathLbl = "AMD+";
        else if (path == 4) pathLbl = "FPK";
        else if (path == 5) pathLbl = "INTL";
        pathBtn.setText(pathLbl);
        pathBtn.setBackgroundColor(path == 0 ? CHIP_BG_OFF : CHIP_BG_ON);

        lgtBtn.setText(is48L ? "48L" : "6L");
        lgtBtn.setBackgroundColor(is48L ? CHIP_BG_WARN : CHIP_BG_OFF);

        tierBtn.setText(isG4 ? "G4" : "G8");
        tierBtn.setBackgroundColor(isG4 ? CHIP_BG_WARN : CHIP_BG_ON);

        shdBtn.setText("SHD");
        shdBtn.setBackgroundColor(isShd ? CHIP_BG_ON : CHIP_BG_OFF);

        modeBtn.setText(isAct ? "ACT" : "TACT");
        modeBtn.setBackgroundColor(isAct ? CHIP_BG_ON : CHIP_BG_OFF);

        orbitBtn.setText("ORBIT");
        orbitBtn.setBackgroundColor(isOrbit ? CHIP_BG_ON : CHIP_BG_OFF);

        if (turnBtn != null) {
            turnBtn.setVisibility(isAct ? View.GONE : View.VISIBLE);
            turnBtn.setText(isTacEnd ? "RST" : "TURN");
            turnBtn.setBackgroundColor(isTacEnd ? CHIP_BG_WARN : CHIP_BG_ON);
        }
    }

    private void queueAndRefresh(Runnable glTask) {
        glView.queueEvent(() -> {
            glTask.run();
            runOnUiThread(this::refreshChips);
        });
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        if (android.os.Build.VERSION.SDK_INT >= 30) {
            getWindow().setDecorFitsSystemWindows(false);
            WindowManager.LayoutParams lp = getWindow().getAttributes();
            lp.layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS;
            getWindow().setAttributes(lp);
        } else if (android.os.Build.VERSION.SDK_INT >= 28) {
            WindowManager.LayoutParams lp = getWindow().getAttributes();
            lp.layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES;
            getWindow().setAttributes(lp);
        }
        requestMaxRefreshRate();

        final boolean autoBench = getIntent() != null && getIntent().getBooleanExtra("bench", false);

        FrameLayout root = new FrameLayout(this);

        glView = new GLSurfaceView(this);
        glView.setEGLContextClientVersion(3);
        glView.setEGLConfigChooser(8, 8, 8, 8, 24, 0);
        glView.setPreserveEGLContextOnPause(false);
        glView.setRenderer(new GLSurfaceView.Renderer() {
            @Override public void onSurfaceCreated(GL10 gl, EGLConfig config) {
                nativeInit();
                if (autoBench) nativeRunBench();
                runOnUiThread(MainActivity.this::refreshChips);
            }
            @Override public void onSurfaceChanged(GL10 gl, int width, int height) {
                viewW = Math.max(1, width);
                viewH = Math.max(1, height);
                nativeResize(viewW, viewH);
                runOnUiThread(MainActivity.this::applySurfaceFrameRate);
            }
            @Override public void onDrawFrame(GL10 gl) {
                nativeDraw();
            }
        });
        glView.setRenderMode(GLSurfaceView.RENDERMODE_CONTINUOUSLY);
        root.addView(glView, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));

        // Minimal telemetry HUD pill (top-left)
        hudText = new TextView(this);
        hudText.setTextColor(Color.rgb(225, 238, 250));
        hudText.setBackgroundColor(Color.argb(150, 12, 18, 28));
        hudText.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f);
        hudText.setTypeface(Typeface.MONOSPACE);
        hudText.setPadding(18, 10, 18, 10);
        hudText.setText("Initializing GLES3...");
        final FrameLayout.LayoutParams hudLp = new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.WRAP_CONTENT, FrameLayout.LayoutParams.WRAP_CONTENT,
                Gravity.TOP | Gravity.START);
        hudLp.setMargins(20, 16, 0, 0);
        root.addView(hudText, hudLp);

        // Compact control chips (top-right)
        final LinearLayout bar = new LinearLayout(this);
        bar.setOrientation(LinearLayout.HORIZONTAL);
        pathBtn = makeChip("FPK");
        pathBtn.setOnClickListener(v -> queueAndRefresh(MainActivity::nativeTogglePath));
        lgtBtn = makeChip("6L");
        lgtBtn.setOnClickListener(v -> queueAndRefresh(MainActivity::nativeToggleLights));
        tierBtn = makeChip("G8");
        tierBtn.setOnClickListener(v -> queueAndRefresh(MainActivity::nativeToggleTop4));
        shdBtn = makeChip("SHD");
        shdBtn.setOnClickListener(v -> queueAndRefresh(MainActivity::nativeToggleShadows));
        Button benchBtn = makeChip("BENCH");
        benchBtn.setBackgroundColor(CHIP_BG_PLAIN);
        benchBtn.setOnClickListener(v -> glView.queueEvent(MainActivity::nativeRunBench));
        modeBtn = makeChip("TACT");
        modeBtn.setOnClickListener(v -> queueAndRefresh(MainActivity::nativeToggleMode));
        orbitBtn = makeChip("ORBIT");
        orbitBtn.setOnClickListener(v -> queueAndRefresh(MainActivity::nativeToggleAutoOrbit));
        turnBtn = makeChip("TURN");
        turnBtn.setOnClickListener(v -> queueAndRefresh(() -> {
            if ((nativeGetUiState() & 512) != 0) nativeResetTactical();
            else nativeEndTurn();
        }));
        Button[] btns = new Button[] { pathBtn, lgtBtn, tierBtn, shdBtn, benchBtn, modeBtn, orbitBtn, turnBtn };
        for (int i = 0; i < btns.length; ++i) {
            LinearLayout.LayoutParams btnLp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            if (i > 0) btnLp.setMargins(10, 0, 0, 0);
            bar.addView(btns[i], btnLp);
        }
        final FrameLayout.LayoutParams barLp = new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.WRAP_CONTENT, FrameLayout.LayoutParams.WRAP_CONTENT,
                Gravity.TOP | Gravity.END);
        barLp.setMargins(0, 14, 20, 0);
        root.addView(bar, barLp);

        // Keep HUD text and control chips clear of punch-hole/notch camera cutouts while GL draws edge-to-edge.
        root.setOnApplyWindowInsetsListener((v, insets) -> {
            int left = 0, top = 0, right = 0;
            if (android.os.Build.VERSION.SDK_INT >= 30) {
                Insets cut = insets.getInsets(WindowInsets.Type.displayCutout());
                left = cut.left;
                top = cut.top;
                right = cut.right;
            } else if (android.os.Build.VERSION.SDK_INT >= 28) {
                DisplayCutout dc = insets.getDisplayCutout();
                if (dc != null) {
                    left = dc.getSafeInsetLeft();
                    top = dc.getSafeInsetTop();
                    right = dc.getSafeInsetRight();
                }
            }
            hudLp.setMargins(20 + left, 16 + top, 0, 0);
            hudText.setLayoutParams(hudLp);
            barLp.setMargins(0, 14 + top, 20 + right, 0);
            bar.setLayoutParams(barLp);
            return insets;
        });

        setContentView(root);
        hideSystemUI();
    }

    private Button makeChip(String label) {
        Button b = new Button(this);
        b.setText(label);
        b.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        b.setTextColor(Color.WHITE);
        b.setBackgroundColor(CHIP_BG_OFF);
        b.setPadding(24, 6, 24, 6);
        b.setMinimumHeight(0);
        b.setMinimumWidth(0);
        return b;
    }

    private void hideSystemUI() {
        View decor = getWindow().getDecorView();
        WindowInsetsController ic = decor.getWindowInsetsController();
        if (ic != null) {
            ic.hide(WindowInsets.Type.statusBars() | WindowInsets.Type.navigationBars());
            ic.setSystemBarsBehavior(WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE);
        }
    }

    @Override
    public boolean onTouchEvent(MotionEvent ev) {
        int action = ev.getActionMasked();
        int count = ev.getPointerCount();

        if (action == MotionEvent.ACTION_DOWN) {
            startX = lastX = ev.getX(0);
            startY = lastY = ev.getY(0);
            moved = false;
            twoFinger = false;
            return true;
        }
        if (action == MotionEvent.ACTION_POINTER_DOWN && count >= 2) {
            twoFinger = true;
            moved = true;
            float dx = ev.getX(1) - ev.getX(0);
            float dy = ev.getY(1) - ev.getY(0);
            lastSpan = (float) Math.hypot(dx, dy);
            lastMidX = 0.5f * (ev.getX(0) + ev.getX(1));
            lastMidY = 0.5f * (ev.getY(0) + ev.getY(1));
            return true;
        }
        if (action == MotionEvent.ACTION_MOVE) {
            if (twoFinger && count >= 2) {
                float dx = ev.getX(1) - ev.getX(0);
                float dy = ev.getY(1) - ev.getY(0);
                float span = (float) Math.hypot(dx, dy);
                float midX = 0.5f * (ev.getX(0) + ev.getX(1));
                float midY = 0.5f * (ev.getY(0) + ev.getY(1));
                if (lastSpan > 10f && span > 10f) {
                    final float zf = lastSpan / span;
                    glView.queueEvent(() -> nativeZoom(zf));
                }
                final float pr = -(midX - lastMidX) * 0.025f;
                final float pf =  (midY - lastMidY) * 0.025f;
                glView.queueEvent(() -> nativePan(pr, pf));
                lastSpan = span;
                lastMidX = midX;
                lastMidY = midY;
            } else if (!twoFinger && count == 1) {
                float x = ev.getX(0), y = ev.getY(0);
                float dx = x - lastX, dy = y - lastY;
                if (Math.hypot(x - startX, y - startY) > 16f) moved = true;
                if (moved) {
                    final float dyaw = -dx * 0.006f;
                    final float dpitch = dy * 0.005f;
                    glView.queueEvent(() -> nativeOrbit(dyaw, dpitch));
                }
                lastX = x;
                lastY = y;
            }
            return true;
        }
        if (action == MotionEvent.ACTION_UP) {
            if (!moved && !twoFinger) {
                final float nx = (2.0f * ev.getX(0)) / (float) viewW - 1.0f;
                final float ny = 1.0f - (2.0f * ev.getY(0)) / (float) viewH;
                glView.queueEvent(() -> nativeTap(nx, ny));
            }
            twoFinger = false;
            return true;
        }
        if (action == MotionEvent.ACTION_POINTER_UP && count <= 2) {
            twoFinger = false;
        }
        return super.onTouchEvent(ev);
    }

    private float targetRefreshHz = 120.0f;

    @SuppressWarnings("deprecation")
    private void requestMaxRefreshRate() {
        Display d = (android.os.Build.VERSION.SDK_INT >= 30)
                ? getDisplay()
                : getWindowManager().getDefaultDisplay();
        if (d == null) return;
        Display.Mode cur = d.getMode();
        Display.Mode best = cur;
        for (Display.Mode m : d.getSupportedModes()) {
            if (m.getPhysicalWidth() == cur.getPhysicalWidth()
                    && m.getPhysicalHeight() == cur.getPhysicalHeight()
                    && m.getRefreshRate() > best.getRefreshRate()) {
                best = m;
            }
        }
        targetRefreshHz = best.getRefreshRate();
        WindowManager.LayoutParams lp = getWindow().getAttributes();
        if (lp.preferredDisplayModeId != best.getModeId()) {
            lp.preferredDisplayModeId = best.getModeId();
            lp.preferredRefreshRate = best.getRefreshRate();
            getWindow().setAttributes(lp);
        }
    }

    private void applySurfaceFrameRate() {
        if (glView == null || glView.getHolder() == null) return;
        Surface s = glView.getHolder().getSurface();
        if (s == null || !s.isValid()) return;
        if (android.os.Build.VERSION.SDK_INT >= 31) {
            s.setFrameRate(targetRefreshHz,
                    Surface.FRAME_RATE_COMPATIBILITY_FIXED_SOURCE,
                    Surface.CHANGE_FRAME_RATE_ALWAYS);
        } else if (android.os.Build.VERSION.SDK_INT >= 30) {
            s.setFrameRate(targetRefreshHz, Surface.FRAME_RATE_COMPATIBILITY_FIXED_SOURCE);
        }
    }

    @Override protected void onResume() {
        super.onResume();
        hideSystemUI();
        requestMaxRefreshRate();
        glView.onResume();
        applySurfaceFrameRate();
        uiHandler.post(hudTick);
    }

    @Override protected void onPause() {
        uiHandler.removeCallbacks(hudTick);
        glView.onPause();
        super.onPause();
    }
}
