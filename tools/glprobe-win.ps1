$ErrorActionPreference = 'Stop'
$src = @'
using System;
using System.Text;
using System.Runtime.InteropServices;

public class GlProbe {
    [DllImport("user32.dll")] public static extern IntPtr CreateWindowEx(uint ex, string cls, string name, uint style, int x, int y, int w, int h, IntPtr parent, IntPtr menu, IntPtr inst, IntPtr param);
    [DllImport("user32.dll")] public static extern bool DestroyWindow(IntPtr h);
    [DllImport("user32.dll")] public static extern IntPtr GetDC(IntPtr h);
    [DllImport("user32.dll")] public static extern int ReleaseDC(IntPtr h, IntPtr dc);

    [StructLayout(LayoutKind.Sequential)]
    public struct PIXELFORMATDESCRIPTOR {
        public ushort nSize; public ushort nVersion; public uint dwFlags; public byte iPixelType;
        public byte cColorBits; public byte cRedBits; public byte cRedShift; public byte cGreenBits; public byte cGreenShift;
        public byte cBlueBits; public byte cBlueShift; public byte cAlphaBits; public byte cAlphaShift;
        public byte cAccumBits; public byte cAccumRedBits; public byte cAccumGreenBits; public byte cAccumBlueBits; public byte cAccumAlphaBits;
        public byte cDepthBits; public byte cStencilBits; public byte cAuxBuffers; public byte iLayerType; public byte bReserved;
        public uint dwLayerMask; public uint dwVisibleMask; public uint dwDamageMask;
    }

    [DllImport("gdi32.dll")] public static extern int ChoosePixelFormat(IntPtr hdc, ref PIXELFORMATDESCRIPTOR pfd);
    [DllImport("gdi32.dll")] public static extern bool SetPixelFormat(IntPtr hdc, int fmt, ref PIXELFORMATDESCRIPTOR pfd);
    [DllImport("opengl32.dll")] public static extern IntPtr wglCreateContext(IntPtr hdc);
    [DllImport("opengl32.dll")] public static extern bool wglMakeCurrent(IntPtr hdc, IntPtr gl);
    [DllImport("opengl32.dll")] public static extern bool wglDeleteContext(IntPtr gl);
    [DllImport("opengl32.dll")] public static extern IntPtr glGetString(int name);

    const uint PFD_DRAW_TO_WINDOW = 0x4, PFD_SUPPORT_OPENGL = 0x20, PFD_DOUBLEBUFFER = 0x1;
    const uint WS_POPUP = 0x80000000;

    static string S(IntPtr p) { return p == IntPtr.Zero ? "(null)" : Marshal.PtrToStringAnsi(p); }

    public static string Run() {
        StringBuilder sb = new StringBuilder();
        IntPtr hwnd = CreateWindowEx(0, "Static", "glprobe", WS_POPUP, 0, 0, 64, 64, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero);
        if (hwnd == IntPtr.Zero) return "CreateWindowEx failed";
        try {
            IntPtr hdc = GetDC(hwnd);
            if (hdc == IntPtr.Zero) return "GetDC failed";
            try {
                PIXELFORMATDESCRIPTOR pfd = new PIXELFORMATDESCRIPTOR();
                pfd.nSize = (ushort)Marshal.SizeOf(typeof(PIXELFORMATDESCRIPTOR));
                pfd.nVersion = 1;
                pfd.dwFlags = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER;
                pfd.iPixelType = 0; // PFD_TYPE_RGBA
                pfd.cColorBits = 32;
                pfd.cDepthBits = 24;
                int pf = ChoosePixelFormat(hdc, ref pfd);
                if (pf == 0) return "ChoosePixelFormat failed";
                if (!SetPixelFormat(hdc, pf, ref pfd)) return "SetPixelFormat failed";
                IntPtr gl = wglCreateContext(hdc);
                if (gl == IntPtr.Zero) return "wglCreateContext failed";
                try {
                    if (!wglMakeCurrent(hdc, gl)) return "wglMakeCurrent failed";
                    sb.AppendLine("GL_VERSION   : " + S(glGetString(0x1F02)));
                    sb.AppendLine("GL_RENDERER  : " + S(glGetString(0x1F01)));
                    sb.AppendLine("GL_VENDOR    : " + S(glGetString(0x1F00)));
                    string ext = S(glGetString(0x1F03)) ?? "";
                    sb.AppendLine("ARB_compute_shader               : " + ext.Contains("GL_ARB_compute_shader"));
                    sb.AppendLine("ARB_shader_storage_buffer_object : " + ext.Contains("GL_ARB_shader_storage_buffer_object"));
                    sb.AppendLine("EXT_texture_integer              : " + ext.Contains("GL_EXT_texture_integer"));
                    sb.AppendLine("extension_count                  : " + ext.Split(' ').Length);
                } finally { wglDeleteContext(gl); }
            } finally { ReleaseDC(hwnd, hdc); }
        } finally { DestroyWindow(hwnd); }
        return sb.ToString();
    }
}
'@
Add-Type -TypeDefinition $src -Language CSharp
[GlProbe]::Run()
