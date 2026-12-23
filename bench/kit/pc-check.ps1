# pc-check.ps1 - measures RAM speed, GPU copy speed and free VRAM on Windows.
#
# What it does:    reads hardware info, copies test data between RAM and the GPU, prints the speeds.
# What it changes: nothing on the PC. It borrows up to 3 GB of RAM and 256 MB of VRAM for a few
#                  seconds and gives them back. It writes ONE file: a result .json next to this script.
#                  (Windows also makes small temporary files while it compiles the C# part below.)
# What it needs:   Windows 10 or 11 and the normal NVIDIA driver. No admin, no internet, no install.
# What it skips:   computer name, user name and serial numbers are never read. The names of the
#                  busiest programs are shown on screen only, not saved.
#
# Run it from the folder that holds this file:
#   powershell -NoProfile -ExecutionPolicy Bypass -File .\pc-check.ps1

param([string]$OutDir = $PSScriptRoot)

$code = @'
using System;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;

// Ask for full-speed code. Without this line the read loop below is several times too slow.
[assembly: Debuggable(DebuggableAttribute.DebuggingModes.IgnoreSymbolStoreSequencePoints)]

public static class RamTest
{
    const int Words = 16 * 1024 * 1024;   // 128 MB per thread, larger than the CPU's cache
    static ulong[][] a, b;
    public static ulong Sink;             // stops the compiler from removing the reads

    public static void Setup(int threads)
    {
        a = new ulong[threads][];
        b = new ulong[threads][];
        for (int t = 0; t < threads; t++)
        {
            a[t] = new ulong[Words];
            b[t] = new ulong[Words];
            for (int i = 0; i < Words; i += 512) { a[t][i] = (ulong)i; b[t][i] = 1; }
        }
    }

    public static void Free() { a = null; b = null; GC.Collect(); }

    static ulong Read(ulong[] x)
    {
        ulong s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int i = 0; i + 3 < x.Length; i += 4) { s0 += x[i]; s1 += x[i + 1]; s2 += x[i + 2]; s3 += x[i + 3]; }
        return s0 + s1 + s2 + s3;
    }

    // How fast one core can run the read loop when the data is already in its cache.
    // RAM results are only trustworthy when they stay well below this.
    public static double LoopLimit()
    {
        ulong[] x = new ulong[2048];
        double best = 0;
        for (int k = 0; k < 20; k++)
        {
            Stopwatch w = Stopwatch.StartNew();
            for (int i = 0; i < 20000; i++) Sink += Read(x);
            best = Math.Max(best, 20000.0 * x.Length * 8 / w.Elapsed.TotalSeconds / 1e9);
            Thread.Sleep(10);
        }
        return best;
    }

    // Returns GB/s (1 GB = 1,000,000,000 bytes). For a copy, each byte is counted once.
    public static double Run(int threads, int passes, bool copy)
    {
        ManualResetEvent go = new ManualResetEvent(false);
        CountdownEvent ready = new CountdownEvent(threads);
        Thread[] ts = new Thread[threads];
        ulong[] sums = new ulong[threads * 16];
        for (int t = 0; t < threads; t++)
        {
            int id = t;
            ts[t] = new Thread(delegate()
            {
                ready.Signal();
                go.WaitOne();
                for (int p = 0; p < passes; p++)
                {
                    if (copy) Buffer.BlockCopy(a[id], 0, b[id], 0, Words * 8);
                    else sums[id * 16] += Read(a[id]);
                }
            });
            ts[t].Start();
        }
        ready.Wait();
        Stopwatch w = Stopwatch.StartNew();
        go.Set();
        for (int t = 0; t < threads; t++) ts[t].Join();
        w.Stop();
        for (int t = 0; t < threads; t++) Sink += sums[t * 16];
        return (double)threads * passes * Words * 8 / w.Elapsed.TotalSeconds / 1e9;
    }
}

public static class GpuTest
{
    const string Lib = "nvcuda.dll";      // installed with the NVIDIA driver
    [DllImport(Lib)] static extern int cuInit(uint flags);
    [DllImport(Lib)] static extern int cuDriverGetVersion(out int v);
    [DllImport(Lib)] static extern int cuDeviceGet(out int dev, int ordinal);
    [DllImport(Lib)] static extern int cuDeviceGetName(byte[] name, int len, int dev);
    [DllImport(Lib)] static extern int cuDevicePrimaryCtxRetain(out IntPtr ctx, int dev);
    [DllImport(Lib)] static extern int cuDevicePrimaryCtxRelease_v2(int dev);
    [DllImport(Lib)] static extern int cuCtxSetCurrent(IntPtr ctx);
    [DllImport(Lib)] static extern int cuCtxSynchronize();
    [DllImport(Lib)] static extern int cuMemGetInfo_v2(out UIntPtr free, out UIntPtr total);
    [DllImport(Lib)] static extern int cuMemAlloc_v2(out ulong ptr, UIntPtr bytes);
    [DllImport(Lib)] static extern int cuMemFree_v2(ulong ptr);
    [DllImport(Lib)] static extern int cuMemAllocHost_v2(out IntPtr p, UIntPtr bytes);
    [DllImport(Lib)] static extern int cuMemFreeHost(IntPtr p);
    [DllImport(Lib)] static extern int cuMemsetD32_v2(ulong dst, uint value, UIntPtr count);
    [DllImport(Lib)] static extern int cuMemcpyHtoD_v2(ulong dst, IntPtr src, UIntPtr bytes);
    [DllImport(Lib)] static extern int cuMemcpyDtoH_v2(IntPtr dst, ulong src, UIntPtr bytes);

    const long Total = 256L * 1024 * 1024;
    static int dev;
    static IntPtr ctx, pinned, normal;
    static ulong vram;

    static void Ok(int code, string what)
    {
        if (code != 0) throw new Exception(what + " failed with CUDA error " + code);
    }

    public static string Open()
    {
        Ok(cuInit(0), "cuInit");
        Ok(cuDeviceGet(out dev, 0), "cuDeviceGet");
        Ok(cuDevicePrimaryCtxRetain(out ctx, dev), "cuDevicePrimaryCtxRetain");
        Ok(cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
        byte[] n = new byte[128];
        Ok(cuDeviceGetName(n, n.Length, dev), "cuDeviceGetName");
        return Encoding.ASCII.GetString(n).Split('\0')[0];
    }

    public static int CudaVersion() { int v; Ok(cuDriverGetVersion(out v), "cuDriverGetVersion"); return v; }

    // Returns free and total VRAM in MiB, as CUDA programs such as llama.cpp see it.
    public static double[] Vram()
    {
        UIntPtr f, t;
        Ok(cuMemGetInfo_v2(out f, out t), "cuMemGetInfo");
        return new double[] { f.ToUInt64() / 1048576.0, t.ToUInt64() / 1048576.0 };
    }

    public static void Alloc()
    {
        Ok(cuMemAlloc_v2(out vram, (UIntPtr)(ulong)Total), "cuMemAlloc");
        Ok(cuMemAllocHost_v2(out pinned, (UIntPtr)(ulong)Total), "cuMemAllocHost");
        normal = Marshal.AllocHGlobal((IntPtr)Total);
        byte[] fill = new byte[1024 * 1024];
        for (int i = 0; i < fill.Length; i++) fill[i] = (byte)(i * 31);
        for (long o = 0; o < Total; o += fill.Length)
        {
            Marshal.Copy(fill, 0, new IntPtr(pinned.ToInt64() + o), fill.Length);
            Marshal.Copy(fill, 0, new IntPtr(normal.ToInt64() + o), fill.Length);
        }
    }

    // Moves 256 MB in pieces of the given size, one after another. Returns seconds.
    public static double Run(long piece, bool usePinned, bool toGpu)
    {
        IntPtr host = usePinned ? pinned : normal;
        UIntPtr n = (UIntPtr)(ulong)piece;
        Stopwatch w = Stopwatch.StartNew();
        for (long o = 0; o + piece <= Total; o += piece)
        {
            IntPtr h = new IntPtr(host.ToInt64() + o);
            if (toGpu) Ok(cuMemcpyHtoD_v2(vram + (ulong)o, h, n), "copy to GPU");
            else Ok(cuMemcpyDtoH_v2(h, vram + (ulong)o, n), "copy from GPU");
            Ok(cuCtxSynchronize(), "cuCtxSynchronize");
        }
        w.Stop();
        return w.Elapsed.TotalSeconds;
    }

    // Keeps the GPU and the PCIe link busy in the background, so that both leave their power-saving state.
    static Thread load;
    static volatile bool stop;
    public static void StartLoad()
    {
        stop = false;
        load = new Thread(delegate()
        {
            if (cuCtxSetCurrent(ctx) != 0) return;
            while (!stop)
            {
                for (int i = 0; i < 50; i++) if (cuMemsetD32_v2(vram, (uint)i, (UIntPtr)(ulong)(Total / 4)) != 0) return;
                if (cuMemcpyHtoD_v2(vram, pinned, (UIntPtr)(ulong)Total) != 0) return;
                cuCtxSynchronize();
            }
        });
        load.IsBackground = true;
        load.Start();
    }
    public static void StopLoad() { stop = true; if (load != null) { load.Join(); load = null; } }

    public static void Close()
    {
        StopLoad();
        if (vram != 0) { cuMemFree_v2(vram); vram = 0; }
        if (pinned != IntPtr.Zero) { cuMemFreeHost(pinned); pinned = IntPtr.Zero; }
        if (normal != IntPtr.Zero) { Marshal.FreeHGlobal(normal); normal = IntPtr.Zero; }
        if (ctx != IntPtr.Zero) { cuDevicePrimaryCtxRelease_v2(dev); ctx = IntPtr.Zero; }
    }
}
'@

function Get-Stats($values) {
    # Middle value and spread of 5 runs.
    $s = @($values | Sort-Object)
    [ordered]@{
        median = [math]::Round($s[[int][math]::Floor($s.Count / 2)], 2)
        min    = [math]::Round($s[0], 2)
        max    = [math]::Round($s[$s.Count - 1], 2)
    }
}

function Try-Get([scriptblock]$block) { try { & $block } catch { $null } }

if ([IntPtr]::Size -ne 8) { Write-Host 'Please run this in 64-bit PowerShell.'; exit 1 }
Add-Type -TypeDefinition $code -ErrorAction Stop
$runs = 5
$result = [ordered]@{ script = 'pc-check 2'; date = (Get-Date).ToString('yyyy-MM-dd HH:mm zzz') }

# --- 1. Hardware info (read only) ---
$cpu = Try-Get { Get-CimInstance Win32_Processor -ErrorAction Stop | Select-Object -First 1 }
$os = Try-Get { Get-CimInstance Win32_OperatingSystem -ErrorAction Stop }
$board = Try-Get { Get-CimInstance Win32_BaseBoard -ErrorAction Stop }
$sticks = @(Try-Get { Get-CimInstance Win32_PhysicalMemory -ErrorAction Stop })
$cores = 8
$freeGB = $null
if ($cpu) { $cores = [int]$cpu.NumberOfCores }
if ($os) { $freeGB = [math]::Round($os.FreePhysicalMemory * 1024 / 1e9, 1) }
$result.pc = [ordered]@{
    cpu                  = if ($cpu) { $cpu.Name.Trim() } else { 'unknown' }
    cores                = $cores
    cpu_busy_percent     = if ($cpu) { $cpu.LoadPercentage } else { $null }
    windows              = if ($os) { "$($os.Caption) $($os.Version)" } else { 'unknown' }
    motherboard          = if ($board) { "$($board.Manufacturer) $($board.Product)" } else { 'unknown' }
    ram_free_gb          = $freeGB
    ram_sticks           = @($sticks | Where-Object { $_ } | ForEach-Object {
        [ordered]@{
            size_gib     = [math]::Round($_.Capacity / 1GB)
            running_mts  = $_.ConfiguredClockSpeed
            reported_mts = $_.Speed
            part         = "$($_.PartNumber)".Trim()
            slot         = $_.DeviceLocator
        }
    })
}

$onPower = Try-Get { Add-Type -AssemblyName System.Windows.Forms -ErrorAction Stop; [string][System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus }   # Online or Offline
$plan = Try-Get { "$(& powercfg /getactivescheme)" -replace '^.*\((.*)\)\s*$', '$1' }
$result.pc.plugged_in = $onPower
$result.pc.power_plan = $plan

# What is keeping the CPU busy? Compare each program's CPU time over two seconds.
$t1 = @{}
Get-Process | ForEach-Object { $t1[$_.Id] = $_.CPU }
Start-Sleep -Seconds 2
$busy = @(Get-Process | Where-Object { $_.Id -ne $PID -and $t1[$_.Id] -and $_.CPU } |
    ForEach-Object { [pscustomobject]@{ Name = $_.ProcessName; Percent = [math]::Round(($_.CPU - $t1[$_.Id]) / 2 / [Environment]::ProcessorCount * 100, 1) } } |
    Where-Object { $_.Percent -ge 1 } | Sort-Object Percent -Descending | Select-Object -First 4)

Write-Host ''
Write-Host "PC:  $($result.pc.cpu), $cores cores, CPU busy now: $($result.pc.cpu_busy_percent)%"
if ($busy.Count) { Write-Host "     Busiest programs: $(@($busy | ForEach-Object { "$($_.Name) $($_.Percent)%" }) -join ', ')" }
if ($onPower -eq 'Offline') { Write-Host '     RUNNING ON BATTERY: plug in the charger, or every number below will be too low.' }
if ($plan) { Write-Host "     Windows power plan: $plan" }
foreach ($s in $result.pc.ram_sticks) {
    Write-Host "RAM: $($s.size_gib) GiB stick in $($s.slot), running at $($s.running_mts) MT/s ($($s.part))"
}

# --- 2. RAM speed ---
Write-Host ''
$maxThreads = [math]::Min($cores, 12)
$wantGB = [math]::Ceiling($maxThreads * 0.27 + 2)
if ($null -ne $freeGB -and $freeGB -lt $wantGB) {
    Write-Host "RAM test skipped: only $freeGB GB of RAM is free and it wants $wantGB. Close some apps and run again."
    $result.ram_skipped = "only $freeGB GB free"
} else {
    Write-Host 'RAM speed in GB/s (middle of 5 runs, lowest to highest in brackets)'
    [RamTest]::Setup($maxThreads)
    try {
        foreach ($copy in $false, $true) { [void][RamTest]::Run($maxThreads, 3, $copy) }   # warm-up
        $limit = [RamTest]::LoopLimit()
        $result.ram_loop_limit_gb_s_per_thread = [math]::Round($limit, 1)
        $result.ram = @(foreach ($t in (1, 2, 4, 6, 8, 12 | Where-Object { $_ -le $maxThreads })) {
            $read = Get-Stats @(1..$runs | ForEach-Object { [RamTest]::Run($t, 4, $false) })
            $copy = Get-Stats @(1..$runs | ForEach-Object { [RamTest]::Run($t, 4, $true) })
            Write-Host ("  {0} thread(s):  read {1,6} ({2} to {3})   copy {4,6} ({5} to {6})" -f `
                $t, $read.median, $read.min, $read.max, $copy.median, $copy.min, $copy.max)
            [ordered]@{ threads = $t; read_gb_s = $read; copy_gb_s = $copy }
        })
        $slow = @($result.ram | Where-Object { $_.read_gb_s.median -gt 0.7 * $limit * $_.threads })
        if ($slow.Count) { Write-Host "  Note: the read numbers at $(@($slow | ForEach-Object { $_.threads }) -join ', ') thread(s) may be too low (test loop limit: $($result.ram_loop_limit_gb_s_per_thread) GB/s per thread)." }
    } finally { [RamTest]::Free() }
}

# --- 3. GPU: free VRAM and copy speed ---
function Get-Smi {
    $fields = 'name,driver_version,memory.total,memory.used,memory.free,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max'
    $line = Try-Get { & nvidia-smi "--query-gpu=$fields" '--format=csv,noheader,nounits' | Select-Object -First 1 }
    if (-not $line) { return $null }
    $v = @("$line" -split ',\s*')
    if ($v.Count -ne 9) { return $null }
    [ordered]@{
        name = $v[0]; driver = $v[1]; total_mib = $v[2]; used_mib = $v[3]; free_mib = $v[4]
        pcie_gen_now = $v[5]; pcie_gen_max = $v[6]; pcie_lanes_now = $v[7]; pcie_lanes_max = $v[8]
    }
}

function Get-GpuState {
    # Asked one at a time, because older drivers reject the whole question if they do not know one name.
    $state = [ordered]@{}
    foreach ($f in 'pstate', 'clocks.sm', 'clocks.mem', 'power.draw', 'enforced.power.limit', 'temperature.gpu',
                   'pcie.link.gen.gpumax', 'pcie.link.gen.hostmax', 'clocks_event_reasons.active') {
        $state[$f] = Try-Get { "$(& nvidia-smi "--query-gpu=$f" '--format=csv,noheader' | Select-Object -First 1)".Trim() }
    }
    $state
}

Write-Host ''
$before = Get-Smi
$gpu = [ordered]@{ nvidia_smi_before_test = $before }
if ($before) {
    Write-Host "GPU: $($before.name), driver $($before.driver)"
    Write-Host "VRAM before the test: $($before.free_mib) MiB free of $($before.total_mib) MiB ($($before.used_mib) MiB used by Windows and open apps)"
}
try {
    $gpu.cuda_name = [GpuTest]::Open()
    $gpu.cuda_driver_api = [GpuTest]::CudaVersion()
    $v = [GpuTest]::Vram()
    $gpu.cuda_free_mib = [math]::Round($v[0])
    $gpu.cuda_total_mib = [math]::Round($v[1])
    Write-Host "VRAM a CUDA program can use now: $($gpu.cuda_free_mib) MiB of $($gpu.cuda_total_mib) MiB"
    if ($v[0] -lt 512) { throw 'less than 512 MiB of VRAM is free, so the copy test was skipped' }
    [GpuTest]::Alloc()

    # The GPU and its PCIe link slow down when idle. Keep both busy for 3 seconds and look at them while they work.
    [GpuTest]::StartLoad()
    try {
        Start-Sleep -Seconds 3
        $awake = Get-Smi
        $gpu.nvidia_smi_link_awake = $awake
        $gpu.state_awake = Get-GpuState
    } finally { [GpuTest]::StopLoad() }
    if ($awake) {
        Write-Host "PCIe link while working: generation $($awake.pcie_gen_now) of $($awake.pcie_gen_max), $($awake.pcie_lanes_now) of $($awake.pcie_lanes_max) lanes"
        $st = $gpu.state_awake
        Write-Host "GPU while working: power state $($st.pstate) (P0 is fastest, P8 is resting), $($st.'clocks.sm'), $($st.'power.draw')"
    }

    Write-Host ''
    Write-Host 'Copy speed, RAM to GPU (middle of 5 runs). "Pinned" RAM is locked in place, which is faster.'
    $gpu.to_gpu = @(foreach ($kb in 256, 1024, 2048, 4096, 16384, 262144) {
        $bytes = [long]$kb * 1024
        $pieces = 256MB / $bytes
        $row = [ordered]@{ piece_mib = $kb / 1024 }
        foreach ($kind in 'pinned', 'normal') {
            $isPinned = $kind -eq 'pinned'
            $sec = @(1..$runs | ForEach-Object { [GpuTest]::Run($bytes, $isPinned, $true) })
            $row["${kind}_gb_s"] = Get-Stats @($sec | ForEach-Object { 256MB / $_ / 1e9 })
            $row["${kind}_us_each"] = Get-Stats @($sec | ForEach-Object { $_ / $pieces * 1e6 })
        }
        Write-Host ("  pieces of {0,6} MiB:  pinned {1,6} GB/s ({2,8} us each)   normal {3,6} GB/s ({4,8} us each)" -f `
            $row.piece_mib, $row.pinned_gb_s.median, $row.pinned_us_each.median, $row.normal_gb_s.median, $row.normal_us_each.median)
        $row
    })
    $back = @(1..$runs | ForEach-Object { 256MB / [GpuTest]::Run(256MB, $true, $false) / 1e9 })
    $gpu.from_gpu_pinned_gb_s = Get-Stats $back
    Write-Host "Copy speed, GPU to RAM (pinned, 256 MiB): $($gpu.from_gpu_pinned_gb_s.median) GB/s"

    # Is that good for this link? Each lane carries this many GB/s, after the link's own overhead.
    $perLane = @{ '1' = 0.25; '2' = 0.5; '3' = 0.985; '4' = 1.969; '5' = 3.938 }
    if ($awake -and $perLane[$awake.pcie_gen_now] -and $perLane[$awake.pcie_gen_max]) {
        $lanes = [int]$awake.pcie_lanes_now
        $nowMax = [math]::Round($perLane[$awake.pcie_gen_now] * $lanes, 1)
        $gpu.link_limit_gb_s = $nowMax
        Write-Host "This link can carry at most $nowMax GB/s in its present state."
        if ([int]$awake.pcie_gen_now -lt [int]$awake.pcie_gen_max) {
            $gpu.link_held_back = $true
            Write-Host "SLOW LINK: it stayed at generation $($awake.pcie_gen_now) while working. At generation $($awake.pcie_gen_max) the limit would be $([math]::Round($perLane[$awake.pcie_gen_max] * $lanes, 1)) GB/s."
            Write-Host '  Likely causes: running on battery, or a quiet or power-saving mode in Windows or the maker''s app.'
        }
    }
} catch {
    $e = $_.Exception
    while ($e.InnerException) { $e = $e.InnerException }
    $gpu.error = $e.Message
    if (-not $gpu.cuda_name -and $e.Message -notmatch 'CUDA error') { $gpu.error += ' (could not load nvcuda.dll: is the NVIDIA driver installed?)' }
    Write-Host "GPU test stopped: $($gpu.error)"
} finally {
    Try-Get { [GpuTest]::Close() }
}
$result.gpu = $gpu

# --- 4. Save ---
$file = Join-Path $OutDir ('pc-check-' + (Get-Date).ToString('yyyyMMdd-HHmmss') + '.json')
$result | ConvertTo-Json -Depth 8 | Set-Content -Path $file -Encoding ASCII
Write-Host ''
Write-Host "Saved: $file"
