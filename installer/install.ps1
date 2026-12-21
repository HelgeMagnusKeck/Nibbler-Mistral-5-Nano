# install.ps1 - installs Nibbler for this Windows user: checks the PC, copies the program, fetches the model files
# (from Hugging Face, or from a folder with -Source) and checks every file's sha256, then adds Start Menu shortcuts.
# Rerun it to repair or update: files that are already right are kept. "Install Nibbler.cmd" runs it with a
# double-click. Plain ASCII source; runs in Windows PowerShell 5.1 and pwsh 7.
#   install.ps1                          to %LOCALAPPDATA%\Nibbler, the model files from Hugging Face (45 GB)
#   install.ps1 -Target D:\Nibbler       another folder
#   install.ps1 -Source E:\LLM [-Link]   model files from a folder (found by file name, checked by sha256);
#                                        -Link: hard links instead of copies when the folder is on the same drive
#   install.ps1 -ModelDir D:\Models\Qwen4   the model folder: keep the checkpoint (43.7 GB of the 45) in this folder
#                                        instead of the install folder. Files already there are used where they are
#                                        (checked by sha256), missing ones are fetched into it, and a copy in the
#                                        install folder is removed. Nothing else in the folder is ever deleted. Kept
#                                        in settings.json ("modelDir", which the Nibbler app's setup writes too), so
#                                        a rerun keeps it; -NoModelDir puts the checkpoint back in the install folder
#                                        (taken from the model folder, whose files stay)
#   The checkpoint is NVIDIA's (models.json "checkpoints"). RadixArk's, which earlier versions could install (11 shards,
#   model-000NN-of-00011.safetensors), is no longer supported: in the install folder NVIDIA's is fetched in its place
#   (asked first; -Unattended takes yes) and RadixArk's files go once NVIDIA's are all there; a model folder that holds
#   it is refused, and nothing in it is touched
#   install.ps1 -NoW4                    without the dense W4 side file (models\w4, 0.8 GB): it is not downloaded, and
#                                        settings.json says "w4": false (the server starts with --no-w4: the dense
#                                        matrices in 8-bit, slower writing). A side file already there stays where it is.
#                                        -W4 turns it on again (downloads it if missing or wrong, "w4": true). Without
#                                        either the setting is kept (absent: on); asked once when it is not set yet
#   install.ps1 -Port 8086               the server's port (kept in settings.json)
#   install.ps1 -NoShortcuts             no Start Menu or desktop shortcuts; -DesktopShortcuts: Start/Stop on the desktop
#   install.ps1 -Autostart               start Nibbler (minimized) when this user signs in to Windows; asked otherwise
#   install.ps1 -Unattended              ask nothing, take the defaults
#   install.ps1 -Verify                  hash every model file again (a rerun trusts files it checked before)
#   install.ps1 -Force                   install even when a check of this PC fails
#   -MinRamGB / -MinShareGB / -MinDiskGB / -MinDriver   the limits of the checks (for tests)
#   NIBBLER_HF_BASE (environment)        another host for the downloads than https://huggingface.co (for tests)
# A GPU share too large for the RAM it leaves Windows is a warning, not a failure (the share can be changed after the
# install): the check uses the server's own rule (src/engine/memplan.cpp), and at the end the installed nibbler.exe
# --plan checks again with the settings. tests/installer/install_memory_tests.ps1 tests that arithmetic.
param(
    [string]$Target = '',
    [string]$Source = '',
    [switch]$Link,
    [string]$ModelDir = '',
    [switch]$NoModelDir,
    [switch]$W4,
    [switch]$NoW4,
    [int]$Port = 0,
    [switch]$NoShortcuts,
    [switch]$DesktopShortcuts,
    [switch]$Autostart,
    [switch]$Unattended,
    [switch]$Verify,
    [switch]$Force,
    [double]$MinRamGB = 120,
    [double]$MinShareGB = 32,
    [double]$MinDiskGB = 50,
    [string]$MinDriver = '616.41'
)

$ErrorActionPreference = 'Continue'
$Here = $PSScriptRoot
$HfBase = if ($env:NIBBLER_HF_BASE) { $env:NIBBLER_HF_BASE.TrimEnd('/') } else { 'https://huggingface.co' }
$VcRedistUrl = 'https://aka.ms/vc14/vc_redist.arm64.exe'
$Defaults = [ordered]@{ port = 8085; ctx = 196608; slots = 8; listen = '127.0.0.1'; apiKey = '' }
# Copied to the install folder (uninstall.ps1 removes the same list). The first ones must be in the package.
$Required = @('start-nibbler.ps1', 'stop-nibbler.ps1', 'banner.ps1', 'Start Nibbler.cmd', 'Stop Nibbler.cmd',
              'uninstall.ps1', 'Uninstall Nibbler.cmd', 'models.json', 'LICENSE', 'THIRD-PARTY-NOTICES.md')
$Optional = @('package.json', 'INSTALL.txt', 'nibbler.ico')

function Say([string]$Text, [string]$Color = 'Gray') { Write-Host $Text -ForegroundColor $Color }
function GB([double]$Bytes) { '{0:N1} GB' -f ($Bytes / 1GB) }
function Stop-Install([string]$Text) { Say $Text Red; exit 1 }
# The listen address as the host of a URL on this machine, as start-nibbler.ps1's $pollHost: the loopback for the
# addresses that take every interface (0.0.0.0, "::") and for localhost; any other address is the only one the server
# answers on, so it is used itself
function Get-UrlHost([string]$Listen) {
    if ($Listen -in '', '0.0.0.0', '::', 'localhost') { '127.0.0.1' } elseif ($Listen -like '*:*') { "[$Listen]" } else { $Listen }
}
# This machine's address for other machines, as start-nibbler.ps1's Get-LanAddress: the first IPv4 address of an
# adapter that is up and not the loopback, one with a default gateway before virtual ones without
function Get-LanAddress {
    $found = @()
    foreach ($nic in [Net.NetworkInformation.NetworkInterface]::GetAllNetworkInterfaces()) {
        if ($nic.OperationalStatus -ne 'Up' -or $nic.NetworkInterfaceType -eq 'Loopback') { continue }
        $ip = $nic.GetIPProperties()
        $gateway = @($ip.GatewayAddresses | Where-Object { $_.Address.AddressFamily -eq 'InterNetwork' -and "$($_.Address)" -ne '0.0.0.0' }).Count -gt 0
        foreach ($u in $ip.UnicastAddresses) {
            if ($u.Address.AddressFamily -eq 'InterNetwork' -and -not "$($u.Address)".StartsWith('169.254.')) {
                $found += [pscustomobject]@{ Address = "$($u.Address)"; Gateway = $gateway }
            }
        }
    }
    $pick = @($found | Where-Object Gateway) + @($found | Where-Object { -not $_.Gateway }) | Select-Object -First 1
    if ($pick) { return $pick.Address }
    return ''
}

$CanAsk = -not $Unattended
try { if ([Console]::IsInputRedirected) { $CanAsk = $false } } catch { }
function Ask([string]$Question, [bool]$Default) {
    if (-not $CanAsk) { return $Default }
    $hint = if ($Default) { '[Y/n]' } else { '[y/N]' }
    try { $a = Read-Host "$Question $hint" } catch { return $Default }
    if ([string]::IsNullOrWhiteSpace($a)) { return $Default }
    return $a.Trim().ToLowerInvariant().StartsWith('y')
}

# ---- Native helpers: the GPU's memory share (DXGI), the RAM and hard links ---------------------------------------
$NativeSource = @'
using System;
using System.Runtime.InteropServices;
namespace NibblerSetup {
  [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
  public struct AdapterDesc1 {
    [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 128)] public string Description;
    public uint VendorId, DeviceId, SubSysId, Revision;
    public UIntPtr DedicatedVideoMemory, DedicatedSystemMemory, SharedSystemMemory;
    public uint LuidLow; public int LuidHigh; public uint Flags;
  }
  [ComImport, Guid("29038f61-3839-4626-91fd-086879011a05"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
  interface IAdapter1 {
    void SetPrivateData(); void SetPrivateDataInterface(); void GetPrivateData(); void GetParent();
    void EnumOutputs(); void GetDesc(); void CheckInterfaceSupport();
    [PreserveSig] int GetDesc1(out AdapterDesc1 desc);
  }
  [ComImport, Guid("770aae78-f26f-4dba-a829-253c83d1b387"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
  interface IFactory1 {
    void SetPrivateData(); void SetPrivateDataInterface(); void GetPrivateData(); void GetParent();
    void EnumAdapters(); void MakeWindowAssociation(); void GetWindowAssociation(); void CreateSwapChain();
    void CreateSoftwareAdapter();
    [PreserveSig] int EnumAdapters1(uint index, out IAdapter1 adapter);
  }
  [StructLayout(LayoutKind.Sequential)]
  public struct MemoryStatusEx {
    public uint Length, MemoryLoad;
    public ulong TotalPhys, AvailPhys, TotalPageFile, AvailPageFile, TotalVirtual, AvailVirtual, AvailExtendedVirtual;
  }
  public static class Native {
    [DllImport("dxgi.dll")] static extern int CreateDXGIFactory1(ref Guid riid, [MarshalAs(UnmanagedType.Interface)] out IFactory1 f);
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern bool CreateHardLinkW(string link, string existing, IntPtr security);
    [DllImport("kernel32.dll", SetLastError = true)] static extern bool GlobalMemoryStatusEx(ref MemoryStatusEx m);
    // The adapter with this PCI vendor id (0x10de NVIDIA) and the largest dedicated video memory: { its dedicated
    // memory (the GPU share), its shared system memory (the Windows RAM it can map), LUID low, LUID high }; zeros: none.
    public static ulong[] AdapterMemory(uint vendor) {
      ulong[] best = new ulong[4]; Guid g = typeof(IFactory1).GUID; IFactory1 f;
      if (CreateDXGIFactory1(ref g, out f) != 0) return best;
      for (uint i = 0; i < 16; i++) {
        IAdapter1 a;
        if (f.EnumAdapters1(i, out a) != 0) break;
        AdapterDesc1 d;
        if (a.GetDesc1(out d) == 0 && d.VendorId == vendor && d.DedicatedVideoMemory.ToUInt64() > best[0]) {
          best[0] = d.DedicatedVideoMemory.ToUInt64(); best[1] = d.SharedSystemMemory.ToUInt64();
          best[2] = d.LuidLow; best[3] = unchecked((uint)d.LuidHigh);
        }
        Marshal.ReleaseComObject(a);
      }
      Marshal.ReleaseComObject(f);
      return best;
    }
    // { the RAM Windows has (the modules less the GPU share), what it can hand over now }, as the server reads them
    public static ulong[] RamStatus() {
      MemoryStatusEx m = new MemoryStatusEx(); m.Length = (uint)Marshal.SizeOf(typeof(MemoryStatusEx));
      if (!GlobalMemoryStatusEx(ref m)) return new ulong[2];
      return new ulong[] { m.TotalPhys, m.AvailPhys };
    }
    public static bool HardLink(string link, string existing) { return CreateHardLinkW(link, existing, IntPtr.Zero); }
  }
}
'@
function Initialize-Native {
    # an older installer run in the same session may have defined the type without the memory calls
    $t = 'NibblerSetup.Native' -as [type]
    if ($t) { return [bool]$t.GetMethod('RamStatus') }
    try { Add-Type -TypeDefinition $NativeSource -ErrorAction Stop; return $true } catch { return $false }
}

# ---- The memory plan: the GPU share against the RAM it leaves Windows ---------------------------------------------
# The same rule and numbers as the server's plan (src/engine/memplan.cpp: share_advice, share_advice_text), for the
# check before anything is installed; afterwards the installed nibbler.exe --plan answers with the settings.
# What a start with the installer's defaults needs (192K context, 8 slots, 32 snapshots; nibbler.exe --plan,
# 2026-12-18): the device block with the vision tower and the smallest KV pool ~27 GiB (so a share of at least 32 GB),
# and 22.75 GiB of pinned Windows RAM (tables 20.26, snapshots 2.33, buffers 0.16). Since 2026-12-20 wide copy rounds
# are on by default: +0.56 GiB in the block, snapshots of 77.2 MiB (32: 2.41 GiB).
$DeviceNeedGiB = 27.6
$PinnedNeedGiB = 22.83

# The numbers Windows gives (as src/gpu/counters.cpp system_memory reads them), in bytes, 0 where unknown: $Share and
# $Installed as the checks found them, $Adapter from [NibblerSetup.Native]::AdapterMemory.
function Get-SystemMemory([double]$Share, [double]$Installed, $Adapter) {
    $m = [pscustomobject]@{ Share = $Share; SharedSegment = 0.0; SharedUsed = 0.0; RamTotal = 0.0; RamFree = 0.0; RamInstalled = $Installed }
    if ((Initialize-Native)) {
        $r = [NibblerSetup.Native]::RamStatus()
        $m.RamTotal = [double]$r[0]; $m.RamFree = [double]$r[1]
    }
    if ($m.RamTotal -le 0) {
        $os = Get-CimInstance Win32_OperatingSystem -ErrorAction SilentlyContinue
        if ($os) { $m.RamTotal = [double]$os.TotalVisibleMemorySize * 1KB; $m.RamFree = [double]$os.FreePhysicalMemory * 1KB }
    }
    if ($Adapter -and [double]$Adapter[0] -gt 0) {
        $m.SharedSegment = [double]$Adapter[1]
        # all processes' Shared Usage of the adapter (the counter "GPU Adapter Memory", by its LUID); WMI's names of
        # it do not depend on Windows' language
        $luid = 'luid_0x{0:X8}_0x{1:X8}' -f [uint64]$Adapter[3], [uint64]$Adapter[2]
        foreach ($c in @(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory -ErrorAction SilentlyContinue)) {
            if ([string]$c.Name -like "*$luid*") { $m.SharedUsed += [double]$c.SharedUsage }
        }
    }
    return $m
}

# The GPU share in whole GB that fits: MinGB for the device block, MaxGB so Windows keeps the RAM its programs hold now
# (at most 16 GiB of it), the pinned memory and 2 GiB, and the GPU's shared segment (a fixed fraction of Windows' RAM)
# holds the pinned memory beside what is mapped now, with 1 GiB. MaxGB < MinGB: too little memory for both.
function Get-ShareAdvice($Mem, [double]$DeviceNeed, [double]$PinnedNeed) {
    $overheadGiB = 2.5; $windowsMarginGiB = 2.0; $heldCapGiB = 16.0; $segmentMarginGiB = 1.0
    $total = [double]$Mem.RamTotal
    $installed = if ([double]$Mem.RamInstalled -gt 0) { [double]$Mem.RamInstalled } else { $total + [double]$Mem.Share }
    $min = [Math]::Max(32, [int][Math]::Ceiling(($DeviceNeed / 1GB + $overheadGiB) / 8.0) * 8)
    $held = 0.0
    if ([double]$Mem.RamFree -gt 0 -and $total -gt [double]$Mem.RamFree) { $held = [Math]::Min($heldCapGiB * 1GB, $total - [double]$Mem.RamFree) }
    $ramNeed = $held + $PinnedNeed + $windowsMarginGiB * 1GB
    if ([double]$Mem.SharedSegment -gt 0 -and $total -gt 0) {
        $fraction = [double]$Mem.SharedSegment / $total
        $ramNeed = [Math]::Max($ramNeed, ($PinnedNeed + [double]$Mem.SharedUsed + $segmentMarginGiB * 1GB) / $fraction)
    }
    $max = [int][Math]::Floor(($installed - $ramNeed) / 1GB)
    return [pscustomobject]@{ MinGB = $min; MaxGB = $max; InstalledGiB = $installed / 1GB; WindowsGiB = $installed / 1GB - $max }
}

# What to do in the NVIDIA app, word for word as the server says it; empty when the share fits.
function Get-ShareAdviceText($Mem, $Advice) {
    $share = [double]$Mem.Share / 1GB
    if ($Advice.MaxGB -lt $Advice.MinGB) {
        return ("This PC has too little memory for the model: it needs a GPU share of at least {0} GB and about {1:F0} GB " +
                "for Windows, of {2:F0} GB") -f $Advice.MinGB, $Advice.WindowsGiB, $Advice.InstalledGiB
    }
    # DXGI reports the share a little below the value set: half a GB of slack either way
    if ($share -le $Advice.MaxGB + 0.5 -and $share + 0.5 -ge $Advice.MinGB) { return '' }
    if ($share -gt $Advice.MaxGB) {
        $percent = if ($Advice.InstalledGiB -gt 0) { [int][Math]::Floor(100.0 * $Advice.MaxGB / $Advice.InstalledGiB) } else { 0 }
        return ("Give the GPU a smaller memory share so Windows keeps more of the RAM: NVIDIA app > System > Advanced > " +
                "GPU memory, at most {0} GB (about {1} % of the {2:F0} GB of memory, where the slider shows a percentage; " +
                "Windows then has about {3:F0} GB), then restart the computer. The slider's value and the share Windows " +
                "applies can differ: after the restart, Task Manager > Performance > GPU should show at most {0} GB of " +
                "dedicated GPU memory") -f $Advice.MaxGB, $percent, $Advice.InstalledGiB, $Advice.WindowsGiB
    }
    return ("Give the GPU a larger memory share: NVIDIA app > System > Advanced > GPU memory, at least {0} GB (at most {1} " +
            "GB, so Windows keeps the RAM the model needs), then restart the computer") -f $Advice.MinGB, $Advice.MaxGB
}

# One check line from the advice: a warning when the share leaves Windows too little RAM (or the PC has too little
# memory for both); a share below the least is the share check's failure already.
function Get-MemoryVerdict($Mem, $Advice, [string]$Text) {
    $have = '{0} for Windows, {1} free' -f (GB $Mem.RamTotal), (GB $Mem.RamFree)
    if ([double]$Mem.SharedSegment -gt 0) { $have += ', {0} of it shared GPU memory' -f (GB $Mem.SharedSegment) }
    $warn = $Advice.MaxGB -lt $Advice.MinGB -or [double]$Mem.Share / 1GB -gt $Advice.MaxGB + 0.5
    if ($Advice.MaxGB -lt $Advice.MinGB) { $value = "$have; too little memory for the model and Windows" }
    elseif ($warn) { $value = "{0}; too little for the GPU share of {1}: it may be at most {2} GB" -f $have, (GB $Mem.Share), $Advice.MaxGB }
    else { $value = '{0}; a GPU share of {1}-{2} GB fits' -f $have, $Advice.MinGB, $Advice.MaxGB }
    $fix = if ($Text) { $Text } else { '' }
    return [pscustomobject]@{ Warn = [bool]$warn; Value = $value; Fix = $fix }
}

# nibbler.exe's options from settings.json that change what a start takes (as start-nibbler.ps1 passes them)
function Get-PlanArguments($Settings, [string]$Models) {
    $inv = [Globalization.CultureInfo]::InvariantCulture
    $a = '--plan --models "{0}" --ctx {1} --slots {2}' -f $Models, [int]$Settings['ctx'], [int]$Settings['slots']
    if ([double]$Settings['kvGib'] -gt 0) { $a += ' --kv-gib ' + ([double]$Settings['kvGib']).ToString($inv) }
    if ($Settings['w4'] -eq $false) { $a += ' --no-w4' }   # without the dense W4 side file (-NoW4, the app's setup)
    if ("$($Settings['hostCacheGib'])".Trim() -ne '' -and [double]$Settings['hostCacheGib'] -gt 0) { $a += ' --host-cache-gib ' + ([double]$Settings['hostCacheGib']).ToString($inv) }
    if ([int]$Settings['promptChunk'] -gt 0) { $a += ' --prompt-chunk ' + [int]$Settings['promptChunk'] }
    # kv8, Key16, wide copy rounds and the snapshot stride are the server's defaults since 2026-12-20: false / 0 turn
    # them off
    if ($Settings['kv8'] -eq $true) { $a += ' --kv8' } elseif ($Settings['kv8'] -eq $false) { $a += ' --no-kv8' }
    if ($Settings['qsaKey16'] -eq $true) { $a += ' --qsa-key16' } elseif ($Settings['qsaKey16'] -eq $false) { $a += ' --no-qsa-key16' }
    if ("$($Settings['copyWide'])".Trim() -ne '' -and [int]$Settings['copyWide'] -ge 0) { $a += ' --copy-wide ' + [int]$Settings['copyWide'] }
    if ("$($Settings['snapStride'])".Trim() -ne '' -and [int]$Settings['snapStride'] -ge 0) { $a += ' --snap-stride ' + [int]$Settings['snapStride'] }
    if ($Settings['tablesGpu'] -eq $true) { $a += ' --tables-gpu' }
    if ($Settings['ngramSsd'] -eq $true) {
        $a += ' --ngram-ssd'
        if ("$($Settings['ngramCacheMib'])".Trim() -ne '' -and [int]$Settings['ngramCacheMib'] -gt 0) { $a += ' --ngram-cache-mib ' + [int]$Settings['ngramCacheMib'] }
    }
    if ("$($Settings['snapshots'])".Trim() -ne '' -and [int]$Settings['snapshots'] -ge 0) { $a += ' --snapshots ' + [int]$Settings['snapshots'] }
    if ($Settings['images'] -eq $false) { $a += ' --no-vision' }
    if ($null -ne $Settings['imageMaxPixels']) { $a += ' --image-max-pixels ' + [long]$Settings['imageMaxPixels'] }
    if ($null -ne $Settings['imageCacheMib']) { $a += ' --image-cache-mib ' + [long]$Settings['imageCacheMib'] }
    $md = [string]$Settings['modelDir']
    if ($md -and (Test-Path -LiteralPath $md -PathType Container)) {
        if ($md.EndsWith('\')) { $md += '.' }   # a backslash before the closing quote would escape it
        $a += ' --model-dir "{0}"' -f $md
    }
    return $a
}

# Runs nibbler.exe --plan (src/server/README.md: no GPU work, reads the model files' headers, ~2 s). Plan: its JSON,
# or $null with Why when it gives none (an older nibbler.exe, no answer in time).
function Invoke-NibblerPlan([string]$Exe, [string]$Arguments, [int]$TimeoutSec = 60) {
    $psi = New-Object Diagnostics.ProcessStartInfo $Exe, $Arguments
    $psi.UseShellExecute = $false; $psi.CreateNoWindow = $true
    $psi.RedirectStandardOutput = $true; $psi.RedirectStandardError = $true
    try { $p = [Diagnostics.Process]::Start($psi) }
    catch {
        $e = $_.Exception; if ($e.InnerException) { $e = $e.InnerException }   # not PowerShell's "Exception calling ..."
        return [pscustomobject]@{ Plan = $null; Why = $e.Message }
    }
    $out = $p.StandardOutput.ReadToEndAsync(); $err = $p.StandardError.ReadToEndAsync()
    if (-not $p.WaitForExit($TimeoutSec * 1000)) {
        try { $p.Kill() } catch { }
        return [pscustomobject]@{ Plan = $null; Why = "no answer in $TimeoutSec s" }
    }
    $p.WaitForExit()
    $line = @($out.Result -split "`r?`n" | Where-Object { $_.TrimStart().StartsWith('{') }) | Select-Object -Last 1
    $plan = $null
    if ($line) { try { $plan = $line | ConvertFrom-Json -ErrorAction Stop } catch { } }
    if ($plan -and $plan.format -eq 1) { return [pscustomobject]@{ Plan = $plan; Why = '' } }
    $why = ("exit code {0}: {1}" -f $p.ExitCode, ("$($err.Result) $($out.Result)".Trim() -split "`r?`n" | Select-Object -First 1)).TrimEnd([char[]]': ')
    return [pscustomobject]@{ Plan = $null; Why = $why }
}

# --plan's JSON as the check's numbers: Mem and Advice as above, Text the server's advice, Ok and Error its verdict.
function ConvertFrom-Plan($Plan) {
    $s = $Plan.system
    $mem = if ($s) {
        [pscustomobject]@{ Share = [double]$s.gpuShare; SharedSegment = [double]$s.sharedGpuMemory; SharedUsed = [double]$s.sharedGpuMemoryUsed
                           RamTotal = [double]$s.ramTotal; RamFree = [double]$s.ramFree; RamInstalled = [double]$s.ramInstalled }
    } else { $null }
    $adv = if ($Plan.advice) {
        [pscustomobject]@{ MinGB = [int]$Plan.advice.minShareGb; MaxGB = [int]$Plan.advice.maxShareGb
                           InstalledGiB = [double]$Plan.advice.installedGib; WindowsGiB = [double]$Plan.advice.installedGib - [int]$Plan.advice.maxShareGb }
    } else { $null }
    $text = if ($Plan.advice) { [string]$Plan.advice.text } else { '' }
    return [pscustomobject]@{ Ok = [bool]$Plan.ok; Error = [string]$Plan.error; Mem = $mem; Advice = $adv; Text = $text }
}

# The check line from --plan's answer: the share verdict as above, or the server's refusal for another reason (free
# RAM short now, the share held by another program or too small, a missing file); $null when it says nothing.
function Get-PlanVerdict($Plan) {
    $c = ConvertFrom-Plan $Plan
    $v = $null
    if ($c.Mem -and $c.Advice) { $v = Get-MemoryVerdict $c.Mem $c.Advice $c.Text }
    if (-not $c.Ok -and -not ($v -and $v.Warn)) { return [pscustomobject]@{ Warn = $true; Value = 'the server would not start now'; Fix = $c.Error } }
    if ($v -and $c.Ok -and $Plan.need -and $Plan.plan) {
        $v.Value += '; the server takes {0} of the GPU share (a {1:N1} GB conversation cache) and {2} of the RAM' -f `
            (GB $Plan.need.device), [double]$Plan.plan.kvGib, (GB $Plan.need.pinned)
    }
    return $v
}

# ---- Hashing and copying ------------------------------------------------------------------------------------------
function New-Sha256 {
    # Windows PowerShell's default SHA256 is the managed one, 3x slower than the system's (Cng)
    if ($PSVersionTable.PSEdition -eq 'Desktop') { return (New-Object System.Security.Cryptography.SHA256Cng) }
    return [System.Security.Cryptography.SHA256]::Create()
}
# Reads $From in 8 MB blocks (and writes them to $To if given); returns the sha256 as lower-case hex.
function Invoke-HashCopy([string]$From, [string]$To, [string]$Activity) {
    $alg = New-Sha256
    $buf = New-Object byte[] (8MB)
    $in = [IO.File]::Open($From, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::Read)
    $out = $null
    try {
        if ($To) { $out = [IO.File]::Open($To, [IO.FileMode]::Create, [IO.FileAccess]::Write, [IO.FileShare]::None) }
        $len = $in.Length; $done = 0L
        $tick = [Diagnostics.Stopwatch]::StartNew(); $clock = [Diagnostics.Stopwatch]::StartNew()
        while (($n = $in.Read($buf, 0, $buf.Length)) -gt 0) {
            [void]$alg.TransformBlock($buf, 0, $n, $null, 0)
            if ($out) { $out.Write($buf, 0, $n) }
            $done += $n
            if ($tick.ElapsedMilliseconds -ge 500) {
                $rate = $done / 1MB / [Math]::Max(0.001, $clock.Elapsed.TotalSeconds)
                Write-Progress -Activity $Activity -Status ('{0} of {1}, {2:N0} MB/s' -f (GB $done), (GB $len), $rate) `
                    -PercentComplete ([int](100 * $done / [Math]::Max([int64]1, $len)))
                $tick.Restart()
            }
        }
        [void]$alg.TransformFinalBlock($buf, 0, 0)
    } finally {
        $in.Dispose()
        if ($out) { $out.Dispose() }
        Write-Progress -Activity $Activity -Completed
    }
    return ([BitConverter]::ToString($alg.Hash) -replace '-', '').ToLowerInvariant()
}
function Get-FullPath([string]$Path) { $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path) }
function Test-SameVolume([string]$A, [string]$B) {
    [IO.Path]::GetPathRoot((Get-FullPath $A)).TrimEnd('\') -eq [IO.Path]::GetPathRoot((Get-FullPath $B)).TrimEnd('\')
}
function New-HardLink([string]$NewLink, [string]$Existing) {
    if (Initialize-Native) { return [NibblerSetup.Native]::HardLink($NewLink, $Existing) }
    try { New-Item -ItemType HardLink -Path $NewLink -Value $Existing -ErrorAction Stop | Out-Null; return $true } catch { return $false }
}
function Write-Text([string]$Path, [string]$Text) { [IO.File]::WriteAllText($Path, $Text, (New-Object Text.UTF8Encoding $false)) }

# ---- The package ---------------------------------------------------------------------------------------------------
Say ''
Say 'Nibbler setup' White
$Package = $null
if (Test-Path -LiteralPath (Join-Path $Here 'package.json')) {
    try { $Package = Get-Content -Raw -LiteralPath (Join-Path $Here 'package.json') | ConvertFrom-Json } catch { }
}
# bin\: nibbler.exe and any DLL it needs (package.json's bin; none today); without one of them Windows does not start
# nibbler.exe at all
$BinFiles = @('nibbler.exe')
if ($Package -and $Package.bin) { $BinFiles += @($Package.bin | ForEach-Object { [string]$_ } | Where-Object { $_ -match '^[^\\/:*?"<>|]+$' -and $_ -ne 'nibbler.exe' }) }
$missing = @($Required | Where-Object { -not (Test-Path -LiteralPath (Join-Path $Here $_)) })
$missing += @($BinFiles | Where-Object { -not (Test-Path -LiteralPath (Join-Path $Here "bin\$_")) } | ForEach-Object { "bin\$_" })
if ($missing.Count) {
    Stop-Install ("This folder is not a complete Nibbler package; missing: {0}. Unpack the whole zip and run Install Nibbler.cmd from it." -f ($missing -join ', '))
}
try { $Manifest = Get-Content -Raw -LiteralPath (Join-Path $Here 'models.json') | ConvertFrom-Json } catch { Stop-Install "models.json: $($_.Exception.Message)" }
$Files = @($Manifest.files)
if (-not $Target) { $Target = Join-Path $env:LOCALAPPDATA 'Nibbler' }
$TargetFull = (Get-FullPath $Target).TrimEnd('\')
$ModelsDir = Join-Path $TargetFull 'models'
# The model folder: where the files of the checkpoint (models.json's checkpoints.dir) are kept when not in the install
# folder: -ModelDir, else the "modelDir" an earlier run or the Nibbler app's setup left in settings.json. Its files are
# treated as those in the install folder are (kept when right, replaced when wrong, fetched when missing), but
# nothing else in it is ever deleted. The drafter and the side file stay in the install folder.
function Get-Folder([string]$Path) {
    $p = Get-FullPath $Path
    if ($p.Length -gt 3) { $p = $p.TrimEnd('\') }   # a drive's root keeps its backslash
    return $p
}
$CpDir = if ($Manifest.checkpoints) { [string]$Manifest.checkpoints.dir } else { '' }
$OwnCpDir = if ($CpDir) { Join-Path $ModelsDir $CpDir } else { '' }
$OldModelFolder = ''
try {
    $om = [string](Get-Content -Raw -LiteralPath (Join-Path $TargetFull 'settings.json') -ErrorAction Stop | ConvertFrom-Json).modelDir
    if ($om -and $CpDir) { $OldModelFolder = Get-Folder $om; if ($OldModelFolder -ieq $OwnCpDir) { $OldModelFolder = '' } }
} catch { }
$ModelFolder = $OldModelFolder
if ($NoModelDir) {
    if ($ModelDir) { Stop-Install '-ModelDir and -NoModelDir: give one of them' }
    $ModelFolder = ''
} elseif ($ModelDir) {
    if (-not $CpDir) { Stop-Install "-ModelDir: this package's models.json names no checkpoint folder" }
    $ModelFolder = Get-Folder $ModelDir
    if ($ModelFolder -ieq $OwnCpDir) { $ModelFolder = '' }
    if ($ModelFolder -and ($ModelFolder -ieq $TargetFull -or $ModelFolder.StartsWith($TargetFull + '\', [StringComparison]::OrdinalIgnoreCase))) {
        Stop-Install ('-ModelDir: {0} is inside the install folder. Give a folder outside it, or -NoModelDir for the install folder''s own.' -f $ModelFolder)
    }
} elseif ($ModelFolder -and -not (Test-Path -LiteralPath $ModelFolder -PathType Container)) {
    Stop-Install ('The model folder {0} (settings.json "modelDir") was not found; nothing was changed. Connect its drive, or give the folder again: install.ps1 -ModelDir <folder> (-NoModelDir for the install folder).' -f $ModelFolder)
}
$ModelFolderChanged = $ModelFolder -ine $OldModelFolder
# Where the checkpoint's files were before the folder changed: they are taken from there rather than fetched again
$MovedFrom = @()
if ($ModelFolderChanged) {
    if ($ModelFolder -and $OwnCpDir) { $MovedFrom += $OwnCpDir }
    if ($OldModelFolder) { $MovedFrom += $OldModelFolder }
}
# Where a model file is, or goes
function Get-ModelPath($F) {
    if ($ModelFolder -and [string]$F.dir -eq $CpDir) { return (Join-Path $ModelFolder ([string]$F.name)) }
    return (Join-Path $ModelsDir ("{0}\{1}" -f $F.dir, $F.name))
}
# The checkpoint: models.json's "checkpoints" names it for the folder checkpoints.dir ("files" lists it too, for
# installers that do not know "checkpoints"): the choice whose files are already there (in the model folder; else,
# when that is new, in the install folder), else checkpoints.default. Its files replace those of checkpoints.dir in
# "files". Since RadixArk's checkpoint is no longer offered, the one choice is NVIDIA's.
$Choice = $null
if ($Manifest.checkpoints) {
    $cp = $Manifest.checkpoints
    $choices = @($cp.choices)
    function Get-CompleteIn([string]$Folder) {
        @($choices | Where-Object {
            @($_.files | Where-Object {
                $i = Get-Item -LiteralPath (Join-Path $Folder ([string]$_.name)) -ErrorAction SilentlyContinue
                -not ($i -and $i.Length -eq [int64]$_.size) }).Count -eq 0 })
    }
    $complete = @(Get-CompleteIn $(if ($ModelFolder) { $ModelFolder } else { $OwnCpDir }))
    foreach ($m in $MovedFrom) { if (-not $complete.Count) { $complete = @(Get-CompleteIn $m) } }
    if ($complete.Count) { $Choice = $complete[0] }
    else { $Choice = $choices | Where-Object { $_.id -eq $cp.default } | Select-Object -First 1 }
    if ($Choice) { $Files = @($Files | Where-Object { $_.dir -ne $cp.dir }) + @($Choice.files) }
    # RadixArk's checkpoint (11 shards), which earlier versions could install, is no longer supported. Its shards are
    # told by their names, as models.json no longer lists them.
    function Get-OldShards([string]$Folder) {
        if (-not $Folder) { return @() }
        @(Get-ChildItem -LiteralPath $Folder -File -Force -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -match '^model-\d{5}-of-00011\.safetensors(\.part)?$' })
    }
    # The server loads every *.safetensors of the checkpoint's folder. In the install folder whatever is not this
    # checkpoint's is removed at the end; a model folder is the user's, so one that holds other model files is refused
    if ($ModelFolder -and $Choice -and (Test-Path -LiteralPath $ModelFolder -PathType Container)) {
        $mine = @{}; foreach ($f in @($Choice.files)) { $mine[([string]$f.name).ToLowerInvariant()] = $true }
        $foreign = @(Get-ChildItem -LiteralPath $ModelFolder -File -Force -ErrorAction SilentlyContinue | Where-Object {
            ($_.Name -like '*.safetensors' -or $_.Name -like '*.safetensors.part') -and
                -not $mine.ContainsKey(($_.Name -replace '\.part$', '').ToLowerInvariant()) })
        if ((Get-OldShards $ModelFolder).Count) {
            Stop-Install ('The model folder {0} holds RadixArk''s checkpoint (11 shards, model-00001-of-00011.safetensors ...), which this version of Nibbler no longer supports: it runs NVIDIA''s checkpoint ({1}). Nothing was changed, and the files in {0} are yours: Nibbler never deletes them. Give an empty folder for NVIDIA''s checkpoint (-ModelDir <folder>), or -NoModelDir for the install folder.' -f
                $ModelFolder, (GB ($Choice.files | Measure-Object -Property size -Sum).Sum))
        }
        if ($foreign.Count) {
            Stop-Install ('The model folder {0} holds model files that are not the {1} checkpoint''s ({2}{3}): the server would load them too. Nothing was changed. Give a folder that is empty or holds only that checkpoint (-ModelDir <folder>), or -NoModelDir for the install folder.' -f
                $ModelFolder, $Choice.name, (($foreign | Select-Object -First 3 | ForEach-Object { $_.Name }) -join ', '), $(if ($foreign.Count -gt 3) { ', ...' } else { '' }))
        }
    }
    # RadixArk's checkpoint in the install folder: this installer's own files. NVIDIA's takes its place (a download of
    # its size unless -Source has it), and RadixArk's files go once NVIDIA's are all there (below).
    $oldShards = @(Get-OldShards $OwnCpDir)
    if ($oldShards.Count -and $Choice -and -not $complete.Count) {
        $oldBytes = [int64]0; foreach ($x in $oldShards) { $oldBytes += $x.Length }
        Say ('RadixArk''s checkpoint in {0} ({1} files, {2}) is no longer supported: this version of Nibbler runs NVIDIA''s checkpoint ({3}).' -f
            $OwnCpDir, $oldShards.Count, (GB $oldBytes), (GB ($Choice.files | Measure-Object -Property size -Sum).Sum)) Yellow
        if (-not (Ask '  Fetch NVIDIA''s checkpoint now? RadixArk''s files are removed once it is complete.' $true)) {
            Stop-Install 'Nothing was changed. Run the installer again to switch to NVIDIA''s checkpoint.'
        }
    }
}
# The dense W4 side file (models.json's file in "w4"): settings.json "w4", which the Nibbler app's setup writes too.
# -W4 / -NoW4 set it; without either the setting is kept (absent: on), and when it is not set yet and the file is not
# there, the user is asked once (the answer is kept). Off: the file is not fetched, one already there is left where it
# is (turning it on again needs no download; the server does not read it with --no-w4), and the totals leave it out.
$W4Dir = 'w4'
$SideFiles = @($Files | Where-Object { [string]$_.dir -eq $W4Dir })
$OldW4 = $null
try { $OldW4 = (Get-Content -Raw -LiteralPath (Join-Path $TargetFull 'settings.json') -ErrorAction Stop | ConvertFrom-Json).w4 } catch { }
if ($W4 -and $NoW4) { Stop-Install '-W4 and -NoW4: give one of them' }
if ($NoW4) { $UseW4 = $false }
elseif ($W4) { $UseW4 = $true }
elseif ($OldW4 -is [bool]) { $UseW4 = $OldW4 }
else {
    $UseW4 = $true
    $sideThere = @($SideFiles | Where-Object {
        $i = Get-Item -LiteralPath (Join-Path $ModelsDir ("{0}\{1}" -f $_.dir, $_.name)) -ErrorAction SilentlyContinue
        -not ($i -and $i.Length -eq [int64]$_.size) }).Count -eq 0
    if ($SideFiles.Count -and -not $sideThere) {
        $sideBytes = [int64]0; foreach ($f in $SideFiles) { $sideBytes += [int64]$f.size }
        # the number: src/kern/prod/README.md "W4 defaults" (2026-12-09, A B B A): one request 154.5 -> 186.0 tok/s
        # (+20 %), four at once 350 -> 394 (+13 %)
        $UseW4 = Ask ("  Download the dense W4 side file ({0})? Writing is 13-20 % faster with it (measured 2026-12-09); without it the dense matrices run in 8-bit and long prompts read without the prompt options, more slowly." -f (GB $sideBytes)) $true
    }
}
if (-not $UseW4) { $Files = @($Files | Where-Object { [string]$_.dir -ne $W4Dir }) }
$TotalBytes = [int64]0; foreach ($f in $Files) { $TotalBytes += [int64]$f.size }
if ($Package) { Say ("Version {0}, into {1}" -f $Package.version, $TargetFull) } else { Say "Into $TargetFull" }

# Model files in -Source, by file name (only those with the right size are candidates)
$SourceIndex = @{}
if ($Source) {
    if (-not (Test-Path -LiteralPath $Source -PathType Container)) { Stop-Install "-Source: no folder $Source" }
    $wanted = @{}; foreach ($f in $Files) { $wanted[[string]$f.name] = $true }
    Say "Looking for the model files under $Source ..."
    Get-ChildItem -LiteralPath $Source -Recurse -File -Force -ErrorAction SilentlyContinue |
        Where-Object { $wanted.ContainsKey($_.Name) -and -not $_.FullName.StartsWith($TargetFull + '\', [StringComparison]::OrdinalIgnoreCase) -and
                       -not ($ModelFolder -and $_.DirectoryName -ieq $ModelFolder) } |
        ForEach-Object {
            if (-not $SourceIndex.ContainsKey($_.Name)) { $SourceIndex[$_.Name] = New-Object System.Collections.ArrayList }
            [void]$SourceIndex[$_.Name].Add($_)
        }
}
function Get-Candidates($F) {
    $list = @()
    if ($F.source -is [string] -and $F.source -eq 'bundled') {
        $b = Join-Path $Here ("models\{0}\{1}" -f $F.dir, $F.name)
        if (Test-Path -LiteralPath $b) { $list += Get-Item -LiteralPath $b }
    }
    if ($SourceIndex.ContainsKey([string]$F.name)) { $list += @($SourceIndex[[string]$F.name] | Where-Object { $_.Length -eq [int64]$F.size }) }
    if ([string]$F.dir -eq $CpDir) {
        foreach ($from in $MovedFrom) {
            $m = Get-Item -LiteralPath (Join-Path $from ([string]$F.name)) -ErrorAction SilentlyContinue
            if ($m -and $m.Length -eq [int64]$F.size) { $list += $m }
        }
    }
    return $list
}

# ---- Checks of this PC (nothing is written before they pass) ------------------------------------------------------
$Checks = New-Object System.Collections.ArrayList
# -Warn: shown with its fix, but the install goes on
function Add-Check([string]$Name, [bool]$Ok, [string]$Value, [string]$Fix, [switch]$Warn) {
    [void]$Checks.Add([pscustomobject]@{ Name = $Name; Ok = $Ok; Value = $Value; Fix = $Fix; Warn = [bool]$Warn })
}
Say ''
Say 'Checking this PC' White

# Windows on Arm (Win32_Processor.Architecture 12; the shell itself may run emulated)
$archNames = @{ 0 = 'x86'; 5 = 'ARM'; 9 = 'x64'; 12 = 'ARM64' }
$arch = (Get-CimInstance Win32_Processor -ErrorAction SilentlyContinue | Select-Object -First 1).Architecture
$archText = if ($null -ne $arch -and $archNames.ContainsKey([int]$arch)) { $archNames[[int]$arch] } else { "unknown ($arch)" }
Add-Check 'Windows on Arm' ($archText -eq 'ARM64') $archText 'Nibbler runs only on Windows 11 on Arm laptops with the NVIDIA N1X (RTX Spark) GPU.'

# The GPU and its driver, from nvidia-smi (it also lists an "NVIDIA NPU" without a compute capability)
$smi = (Get-Command nvidia-smi -ErrorAction SilentlyContinue | Select-Object -First 1).Source
if (-not $smi) { $p = Join-Path $env:SystemRoot 'System32\nvidia-smi.exe'; if (Test-Path $p) { $smi = $p } }
$gpu = $null; $seen = @()
if ($smi) {
    $rows = & $smi '--query-gpu=name,compute_cap,driver_version,memory.total' '--format=csv,noheader,nounits' 2>$null
    foreach ($r in @($rows)) {
        if ([string]$r -match '^(.*),\s*([^,]*),\s*([^,]*),\s*([^,]*)$') {
            $g = [pscustomobject]@{ Name = $Matches[1].Trim(); Cap = $Matches[2].Trim(); Driver = $Matches[3].Trim(); MiB = $Matches[4].Trim() }
            $seen += "$($g.Name) ($($g.Cap))"
            if (-not $gpu -and $g.Cap -eq '12.1') { $gpu = $g }
        }
    }
}
$driverFix = "Install the NVIDIA graphics driver $MinDriver or newer: NVIDIA app > Drivers, or https://www.nvidia.com/drivers"
if (-not $smi) {
    Add-Check 'NVIDIA GPU' $false 'nvidia-smi not found' $driverFix
} elseif (-not $gpu) {
    $v = if ($seen.Count) { 'found: ' + ($seen -join '; ') } else { 'nvidia-smi lists no GPU' }
    Add-Check 'NVIDIA GPU' $false $v 'Nibbler needs the NVIDIA N1X GPU (compute capability 12.1).'
} else {
    Add-Check 'NVIDIA GPU' $true "$($gpu.Name), compute capability $($gpu.Cap)" ''
    $dv = $null
    $okDrv = [version]::TryParse($gpu.Driver, [ref]$dv) -and $dv -ge [version]$MinDriver
    Add-Check 'NVIDIA driver' $okDrv "$($gpu.Driver) (needs $MinDriver or newer)" "Update the NVIDIA driver to $MinDriver or newer: NVIDIA app > Drivers, or https://www.nvidia.com/drivers"
}

# The GPU's memory share: DXGI's dedicated video memory of the NVIDIA adapter; nvidia-smi's memory.total agrees
$share = [double]0; $shareFrom = ''; $adapter = $null
if (Initialize-Native) { $adapter = [NibblerSetup.Native]::AdapterMemory(0x10de); $share = [double]$adapter[0]; $shareFrom = 'DXGI' }
if ($share -le 0 -and $gpu -and $gpu.MiB -match '^\d+$') { $share = [double]$gpu.MiB * 1MB; $shareFrom = 'nvidia-smi' }
# installed memory: the modules (Windows itself sees only what the GPU share leaves)
$ram = [double](Get-CimInstance Win32_PhysicalMemory -ErrorAction SilentlyContinue | Measure-Object -Property Capacity -Sum).Sum
if ($ram -le 0) { $ram = [double](Get-CimInstance Win32_ComputerSystem -ErrorAction SilentlyContinue).TotalPhysicalMemory + $share }
Add-Check 'Memory' ($ram -ge $MinRamGB * 1GB) ("{0} installed (needs {1:N0} GB)" -f (GB $ram), $MinRamGB) `
    ("Nibbler needs at least {0:N0} GB of memory (the 128 GB model of the laptop); this one has {1}." -f $MinRamGB, (GB $ram))
# DXGI reports a few MB less than the share set in the NVIDIA app
Add-Check 'GPU memory share' ($share + 256MB -ge $MinShareGB * 1GB) ("{0} (needs {1:N0} GB; from {2})" -f (GB $share), $MinShareGB, $(if ($shareFrom) { $shareFrom } else { 'nowhere' })) `
    ("Give the GPU at least {0:N0} GB: NVIDIA app > System > Advanced > GPU memory, then restart Windows if it asks." -f $MinShareGB)
# Not too large a share either: the RAM it leaves Windows has to hold the server's ~23 GB of pinned memory, and the
# part of that RAM the GPU can map (shared GPU memory) too. A running Nibbler holds that memory itself, so the numbers
# would be wrong; the server checks again at every start.
$MemoryCheck = $null
if ($share -gt 0) {
    $nibblers = @(Get-Process nibbler -ErrorAction SilentlyContinue)
    if ($nibblers.Count) {
        Add-Check 'Memory left to Windows' $true ("not checked while Nibbler runs (PID {0}): it holds part of that memory; the server checks it at every start" -f $nibblers[0].Id) ''
    } else {
        $mem = Get-SystemMemory $share $ram $adapter
        $adv = Get-ShareAdvice $mem ($DeviceNeedGiB * 1GB) ($PinnedNeedGiB * 1GB)
        $MemoryCheck = Get-MemoryVerdict $mem $adv (Get-ShareAdviceText $mem $adv)
        if ($MemoryCheck.Warn) { Add-Check 'Memory left to Windows' $false $MemoryCheck.Value $MemoryCheck.Fix -Warn }
        else { Add-Check 'Memory left to Windows' $true $MemoryCheck.Value '' }
    }
}

# The Visual C++ runtime, if this build of nibbler.exe needs it (package.json says so)
if ($Package -and $Package.vcRuntime) {
    $need = [version]([string]$Package.vcRuntime)
    $rt = Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\ARM64' -ErrorAction SilentlyContinue
    $have = $null
    if ($rt -and $rt.Installed -eq 1) { $have = [version]('{0}.{1}.{2}' -f $rt.Major, $rt.Minor, $rt.Bld) }
    $haveText = if ($have) { "$have" } else { 'not installed' }
    Add-Check 'Visual C++ runtime (ARM64)' ($have -and $have -ge $need) "$haveText (needs $need or newer)" `
        "Install the Microsoft Visual C++ Redistributable for ARM64: $VcRedistUrl"
}

# Free disk space on the target's drive, minus what is already there (or will be a hard link). A model folder on
# another drive takes the checkpoint's bytes, and is checked for what it still has to hold.
$present = [int64]0
$cpElsewhere = [bool]($ModelFolder -and -not (Test-SameVolume $ModelFolder $TargetFull))
$cpTotal = [int64]0; $cpMissing = [int64]0
foreach ($f in $Files) {
    $d = Get-ModelPath $f
    $i = Get-Item -LiteralPath $d -ErrorAction SilentlyContinue
    $pi = Get-Item -LiteralPath "$d.part" -ErrorAction SilentlyContinue
    $have = [int64]0
    if ($i -and $i.Length -eq [int64]$f.size) { $have = $i.Length }
    elseif ($Link -and @(Get-Candidates $f | Where-Object { Test-SameVolume $_.FullName $d }).Count) { $have = [int64]$f.size }
    elseif ($pi) { $have = [Math]::Min($pi.Length, [int64]$f.size) }
    if ($cpElsewhere -and [string]$f.dir -eq $CpDir) { $cpTotal += [int64]$f.size; $cpMissing += [int64]$f.size - $have }
    else { $present += $have }
}
$needBytes = [Math]::Max([double]0, $MinDiskGB * 1GB - $cpTotal - $present)
if ($cpElsewhere) {
    try {
        $mdrive = New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($ModelFolder))
        $mfree = [double]$mdrive.AvailableFreeSpace
        Add-Check 'Free disk space (model folder)' ($mfree -ge $cpMissing) ("{0} free on {1} (needs {2} for the checkpoint in {3})" -f (GB $mfree), $mdrive.Name, (GB $cpMissing), $ModelFolder) `
            ("Free {0} on {1}, or give another folder: install.ps1 -ModelDir <folder>" -f (GB ($cpMissing - $mfree)), $mdrive.Name)
    } catch {
        Add-Check 'Free disk space (model folder)' $false "the drive of $ModelFolder cannot be read" 'Connect the drive, or give another folder: install.ps1 -ModelDir <folder>'
    }
}
try {
    $drive = New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($TargetFull))
    $free = [double]$drive.AvailableFreeSpace
    Add-Check 'Free disk space' ($free -ge $needBytes) ("{0} free on {1} (needs {2}; {3} of model files already there)" -f (GB $free), $drive.Name, (GB $needBytes), (GB $present)) `
        ("Free {0} on {1}, or install to another drive: install.ps1 -Target D:\Nibbler" -f (GB ($needBytes - $free)), $drive.Name)
} catch {
    Add-Check 'Free disk space' $true "could not read the free space of $TargetFull" ''
}

$failed = @($Checks | Where-Object { -not $_.Ok -and -not $_.Warn })
$warned = @($Checks | Where-Object { $_.Warn })
foreach ($c in $Checks) {
    if ($c.Ok) { Say ("  [ok]   {0}: {1}" -f $c.Name, $c.Value) Green }
    elseif ($c.Warn) {
        Say ("  [warn] {0}: {1}" -f $c.Name, $c.Value) Yellow
        Say ("         fix: {0}" -f $c.Fix) Yellow
    } else {
        Say ("  [FAIL] {0}: {1}" -f $c.Name, $c.Value) Red
        Say ("         fix: {0}" -f $c.Fix) Yellow
    }
}
if ($failed.Count) {
    if (-not $Force) { Stop-Install ("{0} check(s) failed; nothing was changed. (-Force installs anyway.)" -f $failed.Count) }
    Say ("{0} check(s) failed; going on because of -Force." -f $failed.Count) Yellow
}
if ($warned.Count) { Say 'The install goes on; Nibbler may not start until the warning above is fixed (the installer checks again at the end).' Yellow }

# ---- The program --------------------------------------------------------------------------------------------------
Say ''
Say 'Program' White
$binTo = Join-Path $TargetFull 'bin'
$exeTo = Join-Path $binTo 'nibbler.exe'
# bin\ in this order: the DLLs, then nibbler.exe, so a server started meanwhile never lacks one
$binFrom = @(Get-ChildItem -LiteralPath (Join-Path $Here 'bin') -File | Sort-Object @{ Expression = { $_.Name -eq 'nibbler.exe' } }, Name)
$running = @(Get-Process nibbler -ErrorAction SilentlyContinue | Where-Object { $_.Path -and $_.Path -eq $exeTo })
if ($running.Count -and (Test-Path -LiteralPath $exeTo)) {
    # Windows keeps a running program's exe and the DLLs it loaded from being replaced: a rerun over a running server
    # goes on only when every file of bin\ is this version's already
    $differ = @($binFrom | Where-Object {
        $t = Get-Item -LiteralPath (Join-Path $binTo $_.Name) -ErrorAction SilentlyContinue
        -not $t -or $t.Length -ne $_.Length -or
            (Invoke-HashCopy $_.FullName '' "Comparing $($_.Name)") -ne (Invoke-HashCopy $t.FullName '' "Comparing $($_.Name)")
    })
    if ($differ.Count) { Stop-Install "Nibbler is running from $TargetFull (PID $($running[0].Id)). Stop it first (Start Menu > Nibbler > Stop Nibbler), then run the installer again." }
}
# the model's folder changes: the files the running server was started on are about to be removed
if ($running.Count -and $ModelFolderChanged) {
    Stop-Install "Nibbler is running from $TargetFull (PID $($running[0].Id)). Stop it first (Start Menu > Nibbler > Stop Nibbler): the model's folder changes."
}
foreach ($d in @($TargetFull, $binTo, $ModelsDir, (Join-Path $TargetFull 'logs'))) {
    New-Item -ItemType Directory -Force -Path $d -ErrorAction Stop | Out-Null
}
# Copy-Item -Force, a few tries: a virus scanner may hold a file it has just seen open for a moment
function Copy-ProgramFile([string]$From, [string]$To) {
    for ($try = 1; ; $try++) {
        try { Copy-Item -LiteralPath $From -Destination $To -Force -ErrorAction Stop; break }
        catch {
            if ($try -ge 5) { Stop-Install ("Could not write {0}: {1} Close the program that has it open, then run the installer again." -f $To, $_.Exception.Message) }
            Start-Sleep -Milliseconds 500
        }
    }
    Unblock-File -LiteralPath $To -ErrorAction SilentlyContinue   # a zip from the internet marks every file
}
$copied = 0
if (-not $running.Count) {   # running: every file of bin\ is this version's (checked above)
    foreach ($b in $binFrom) { Copy-ProgramFile $b.FullName (Join-Path $binTo $b.Name); $copied++ }
    # bin\ holds this version's files only: a DLL an older version shipped would just take room
    $keep = @{}; foreach ($b in $binFrom) { $keep[$b.Name] = $true }
    foreach ($x in @(Get-ChildItem -LiteralPath $binTo -File -ErrorAction SilentlyContinue | Where-Object { -not $keep.ContainsKey($_.Name) })) {
        Remove-Item -LiteralPath $x.FullName -Force -ErrorAction SilentlyContinue
        if (Test-Path -LiteralPath $x.FullName) { Say "  note     bin\$($x.Name) is not part of this version and could not be removed" Yellow }
        else { Say "  removed  bin\$($x.Name) (not part of this version)" }
    }
}
foreach ($n in $Required + $Optional) {
    $from = Join-Path $Here $n
    if (-not (Test-Path -LiteralPath $from)) { continue }
    Copy-ProgramFile $from (Join-Path $TargetFull $n)
    $copied++
}
Say "  $copied files in $TargetFull"

# settings.json: the server's defaults for start-nibbler.ps1; a rerun keeps what is there and adds what is missing
$settingsFile = Join-Path $TargetFull 'settings.json'
$settings = [ordered]@{}
foreach ($k in $Defaults.Keys) { $settings[$k] = $Defaults[$k] }
if (Test-Path -LiteralPath $settingsFile) {
    try {
        $old = Get-Content -Raw -LiteralPath $settingsFile | ConvertFrom-Json -ErrorAction Stop
        foreach ($p in $old.PSObject.Properties) { $settings[$p.Name] = $p.Value }
    } catch {
        Copy-Item -LiteralPath $settingsFile -Destination "$settingsFile.bad" -Force
        Say "  settings.json was not valid JSON (kept as settings.json.bad); writing the defaults" Yellow
    }
}
if ($Port -gt 0) { $settings['port'] = $Port }
# the model folder, for start-nibbler.ps1 (--model-dir), the Nibbler app and the next run of this installer
if ($ModelFolder) { $settings['modelDir'] = $ModelFolder } elseif ($settings.Contains('modelDir')) { $settings.Remove('modelDir') }
# the dense W4 side file on or off, for start-nibbler.ps1 (--no-w4), the Nibbler app and the next run of this installer
$settings['w4'] = [bool]$UseW4
Write-Text $settingsFile (($settings | ConvertTo-Json) + "`r`n")
$listen = [string]$settings.listen
$dashboard = "http://{0}:{1}/" -f (Get-UrlHost $listen), $settings.port
Say ("  settings.json: port {0}, context {1}, {2} slots, listening on {3}{4}" -f $settings.port, $settings.ctx, $settings.slots, $settings.listen, $(if ($settings.apiKey) { ', with an API key' } else { '' }))

# ---- The model files ----------------------------------------------------------------------------------------------
Say ''
Say ("Model files ({0} files, {1})" -f $Files.Count, (GB $TotalBytes)) White
if ($Choice) { Say ("  checkpoint {0} ({1})" -f $Choice.name, $Choice.repo) }
if ($ModelFolder) { Say ('  model folder {0}: the checkpoint''s files are kept there (settings.json "modelDir"; -NoModelDir for the install folder)' -f $ModelFolder) }
if (-not $UseW4 -and $SideFiles.Count) { Say '  without the dense W4 side file (settings.json "w4": false; the server starts with --no-w4): writing is about 13-20 % slower and long prompts read more slowly; install.ps1 -W4 fetches it' }
$CacheFile = Join-Path $ModelsDir '.verified.json'
$Cache = @{}
if (Test-Path -LiteralPath $CacheFile) {
    try { (Get-Content -Raw -LiteralPath $CacheFile | ConvertFrom-Json).PSObject.Properties | ForEach-Object { $Cache[$_.Name] = $_.Value } } catch { }
}
function Test-Cached([string]$Key, $Item, [string]$Sha) {
    $c = $Cache[$Key]
    return [bool]($c -and $c.sha256 -eq $Sha -and [string]$c.size -eq [string]$Item.Length -and [string]$c.mtime -eq [string]$Item.LastWriteTimeUtc.Ticks)
}
function Set-Cached([string]$Key, [string]$Path, [string]$Sha) {
    $i = Get-Item -LiteralPath $Path
    $Cache[$Key] = [pscustomobject]@{ size = [string]$i.Length; mtime = [string]$i.LastWriteTimeUtc.Ticks; sha256 = $Sha }
}
function Save-Cache {
    $o = [ordered]@{}
    foreach ($k in ($Cache.Keys | Sort-Object)) { $o[$k] = $Cache[$k] }
    Write-Text $CacheFile (($o | ConvertTo-Json) + "`r`n")
}

# A file from disk: a hard link (-Link, same drive) or a copy, hashed on the way; $false if its sha256 differs
function Get-FromFile([string]$From, [string]$Dest, [string]$Sha, [string]$Key) {
    $linked = $false
    if ($Link) {
        if (Test-SameVolume $From $Dest) {
            $linked = New-HardLink $Dest $From
            if (-not $linked) { Say "  note     hard link failed for $Key; copying" Yellow }
        } else { Say "  note     $From is on another drive; copying" Yellow }
    }
    $temp = "$Dest.part"
    try {
        if ($linked) { $h = Invoke-HashCopy $Dest '' "Checking $Key" } else { $h = Invoke-HashCopy $From $temp "Copying $Key" }
    } catch {
        Say "  error    $Key from ${From}: $($_.Exception.Message)" Red
        Remove-Item -LiteralPath $temp -Force -ErrorAction SilentlyContinue
        if ($linked) { Remove-Item -LiteralPath $Dest -Force -ErrorAction SilentlyContinue }
        return $false
    }
    if ($h -ne $Sha) {
        Say "  skip     $From (sha256 differs)" Yellow
        if ($linked) { Remove-Item -LiteralPath $Dest -Force } else { Remove-Item -LiteralPath $temp -Force }
        return $false
    }
    if (-not $linked) { Move-Item -LiteralPath $temp -Destination $Dest -Force }
    Say ("  {0} {1}" -f $(if ($linked) { 'linked  ' } else { 'copied  ' }), $Key) Green
    return $true
}

# curl.exe (part of Windows) when BITS cannot work; it resumes a partial .part with -C -
function Invoke-Curl([string]$Url, [string]$Part, [string]$Key, [int64]$Size) {
    $curl = Join-Path $env:SystemRoot 'System32\curl.exe'
    if (-not (Test-Path $curl)) { Say "  error    $Key`: no BITS and no curl.exe to download with" Red; return $false }
    Say "  download $Key with curl.exe"
    & $curl -L --fail --retry 5 --retry-delay 5 -C - -o $Part $Url
    $i = Get-Item -LiteralPath $Part -ErrorAction SilentlyContinue
    if ($i -and $i.Length -eq $Size) { return $true }
    Say "  error    $Key`: curl.exe stopped (exit $LASTEXITCODE); run the installer again to resume" Red
    return $false
}

# BITS, in the foreground with its progress bar; a transfer left by an interrupted run is resumed. BITS keeps the
# partial data in its own temporary file and names the .part only when the transfer is complete.
function Invoke-Download([string]$Url, [string]$Part, [string]$Key, [int64]$Size) {
    $pi = Get-Item -LiteralPath $Part -ErrorAction SilentlyContinue
    if ($pi -and $pi.Length -lt $Size) { return (Invoke-Curl $Url $Part $Key $Size) }   # curl's partial file
    if ($pi) { Remove-Item -LiteralPath $Part -Force }
    if (-not (Get-Command Start-BitsTransfer -ErrorAction SilentlyContinue)) { return (Invoke-Curl $Url $Part $Key $Size) }
    $name = "Nibbler $Key"
    $job = $null
    foreach ($j in @(Get-BitsTransfer -ErrorAction SilentlyContinue | Where-Object { $_.DisplayName -eq $name })) {
        $mine = @($j.FileList | Where-Object { $_.LocalName -eq $Part -and $_.RemoteName -eq $Url }).Count -gt 0
        if ($mine -and -not $job -and "$($j.JobState)" -ne 'Cancelled') { $job = $j }
        else { Remove-BitsTransfer -BitsJob $j -ErrorAction SilentlyContinue }
    }
    try {
        if ($job) {
            Say ("  resume   {0} ({1} of {2} there, {3})" -f $Key, (GB $job.BytesTransferred), (GB $Size), $job.JobState)
            if ("$($job.JobState)" -eq 'Transferred') { Complete-BitsTransfer -BitsJob $job -ErrorAction Stop }
            else { Resume-BitsTransfer -BitsJob $job -ErrorAction Stop }   # waits with progress and completes the job
        } else {
            Say ("  download {0} ({1})" -f $Key, (GB $Size))
            Start-BitsTransfer -Source $Url -Destination $Part -DisplayName $name -Description "$Key, $(GB $Size)" `
                -Priority Foreground -RetryInterval 60 -RetryTimeout 600 -ErrorAction Stop
        }
    } catch {
        Say "  BITS     $Key`: $($_.Exception.Message)" Yellow
        Get-BitsTransfer -ErrorAction SilentlyContinue | Where-Object { $_.DisplayName -eq $name } |
            Remove-BitsTransfer -ErrorAction SilentlyContinue
        return (Invoke-Curl $Url $Part $Key $Size)
    }
    $pi = Get-Item -LiteralPath $Part -ErrorAction SilentlyContinue
    if ($pi -and $pi.Length -eq $Size) { return $true }
    Say ("  error    {0}: the download has {1} bytes, expected {2}" -f $Key, $(if ($pi) { $pi.Length } else { 0 }), $Size) Red
    Remove-Item -LiteralPath $Part -Force -ErrorAction SilentlyContinue
    return $false
}

function Get-FromWeb($F, [string]$Dest, [string]$Sha, [string]$Key) {
    $url = '{0}/{1}/resolve/{2}/{3}' -f $HfBase, $F.source.repo, $F.source.commit, $F.source.path
    $part = "$Dest.part"
    if (-not (Invoke-Download $url $part $Key ([int64]$F.size))) { return $false }
    $h = Invoke-HashCopy $part '' "Checking $Key"
    if ($h -ne $Sha) {
        Say "  BAD      $Key`: the download has sha256 $h, expected $Sha; deleted it" Red
        Remove-Item -LiteralPath $part -Force
        return $false
    }
    Move-Item -LiteralPath $part -Destination $Dest -Force
    Say "  fetched  $Key" Green
    return $true
}

$Bad = @(); $counts = @{ kept = 0; got = 0 }
foreach ($f in $Files) {
    $key = '{0}/{1}' -f $f.dir, $f.name
    $dest = Get-ModelPath $f
    $dir = Split-Path -Parent $dest
    $sha = ([string]$f.sha256).ToLowerInvariant()
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $item = Get-Item -LiteralPath $dest -ErrorAction SilentlyContinue
    if ($item) {
        if ($item.Length -eq [int64]$f.size) {
            if (-not $Verify -and (Test-Cached $key $item $sha)) { Say "  ok       $key (checked before)" Green; $counts.kept++; continue }
            $h = Invoke-HashCopy $dest '' "Checking $key"
            if ($h -eq $sha) { Set-Cached $key $dest $sha; Say "  ok       $key" Green; $counts.kept++; continue }
            Say "  replace  $key (sha256 differs from this version's file)" Yellow
        } else { Say ("  replace  {0} ({1} bytes, this version's file has {2})" -f $key, $item.Length, $f.size) Yellow }
        Remove-Item -LiteralPath $dest -Force
        $Cache.Remove($key)
    }
    $got = $false
    $cands = @(Get-Candidates $f)
    foreach ($c in $cands) { if (Get-FromFile $c.FullName $dest $sha $key) { $got = $true; break } }
    if (-not $got) {
        if ($f.source -is [string]) {
            Say ("  MISSING  {0}: not in this package's models folder{1}" -f $key, $(if ($Source) { ' nor under -Source' } else { '' })) Red
        } else {
            if ($Source) { Say ("  note     {0}: {1} under -Source; downloading it" -f $key, $(if ($cands.Count) { 'no good copy' } else { 'not' })) Yellow }
            $got = Get-FromWeb $f $dest $sha $key
        }
    }
    if ($got) { Set-Cached $key $dest $sha; $counts.got++ } else { $Bad += $key }
    Save-Cache
}
# The server loads every *.safetensors in these folders: anything else there (an older version's file, the other
# checkpoint's shards) must go, but only once every file of this one is in place, so a failed download or switch
# leaves the files that worked (as the app's ModelInstaller does)
$known = @{}; foreach ($f in $Files) { $known[('{0}\{1}' -f $f.dir, $f.name).ToLowerInvariant()] = $true }
# a side file that is off stays checked in the cache: turning it on again needs no new hash
foreach ($f in $SideFiles) { $known[('{0}\{1}' -f $f.dir, $f.name).ToLowerInvariant()] = $true }
# With a model folder the checkpoint's copy in the install folder is no longer read: every checkpoint's files there
# and any other *.safetensors go, once every file is in place. The files of a model folder that is given up stay.
if ($ModelFolder -and $Bad.Count -eq 0) {
    $names = @{}; foreach ($c in @($Manifest.checkpoints.choices)) { foreach ($f in @($c.files)) { $names[([string]$f.name).ToLowerInvariant()] = $true } }
    $gone = 0; $goneBytes = [int64]0
    foreach ($x in @(Get-ChildItem -LiteralPath $OwnCpDir -File -Force -ErrorAction SilentlyContinue)) {
        $base = ($x.Name -replace '\.part$', '').ToLowerInvariant()
        if ($base -like '*.safetensors' -or $names.ContainsKey($base)) {
            Remove-Item -LiteralPath $x.FullName -Force -ErrorAction SilentlyContinue
            if (Test-Path -LiteralPath $x.FullName) { Say "  note     $($x.FullName) could not be removed: a program has it open" Yellow }
            else { $gone++; $goneBytes += $x.Length }
        }
    }
    if ((Test-Path -LiteralPath $OwnCpDir) -and -not @(Get-ChildItem -LiteralPath $OwnCpDir -Force).Count) { Remove-Item -LiteralPath $OwnCpDir -Force }
    if ($gone) { Say ("  removed  the copy in {0} ({1} files, {2}): the checkpoint is read from {3}" -f $OwnCpDir, $gone, (GB $goneBytes), $ModelFolder) Yellow }
}
foreach ($d in @($Files | Where-Object { $Bad.Count -eq 0 -and -not ($ModelFolder -and [string]$_.dir -eq $CpDir) } | ForEach-Object { [string]$_.dir } | Sort-Object -Unique)) {
    foreach ($x in @(Get-ChildItem -LiteralPath (Join-Path $ModelsDir $d) -File -ErrorAction SilentlyContinue |
                     Where-Object { $_.Name -like '*.safetensors' -or $_.Name -like '*.safetensors.part' })) {
        $rel = ('{0}\{1}' -f $d, $x.Name).ToLowerInvariant()
        if (-not $known.ContainsKey($rel) -and -not $known.ContainsKey(($rel -replace '\.part$', ''))) {
            Remove-Item -LiteralPath $x.FullName -Force
            Say "  removed  $d/$($x.Name) (not part of this version; the server would load it)" Yellow
        }
    }
}
if ($Bad.Count -eq 0) {
    foreach ($k in @($Cache.Keys)) { if (-not $known.ContainsKey(($k -replace '/', '\').ToLowerInvariant())) { $Cache.Remove($k) } }
}
Save-Cache

# ---- Shortcuts ----------------------------------------------------------------------------------------------------
$Icon = Join-Path $TargetFull 'nibbler.ico'
function New-Shortcut([string]$Path, [string]$To, [string]$Description, [string]$Arguments = '', [int]$WindowStyle = 1) {
    $sh = New-Object -ComObject WScript.Shell
    $l = $sh.CreateShortcut($Path)
    $l.TargetPath = $To
    $l.Arguments = $Arguments
    $l.WorkingDirectory = $TargetFull
    $l.Description = $Description
    $l.WindowStyle = $WindowStyle            # 1 normal, 7 minimized
    if (Test-Path -LiteralPath $Icon) { $l.IconLocation = "$Icon,0" }
    $l.Save()
}
if (-not $NoShortcuts) {
    Say ''
    Say 'Shortcuts' White
    $menu = Join-Path ([Environment]::GetFolderPath('Programs')) 'Nibbler'
    New-Item -ItemType Directory -Force -Path $menu | Out-Null
    New-Shortcut (Join-Path $menu 'Start Nibbler.lnk') (Join-Path $TargetFull 'Start Nibbler.cmd') 'Start the Nibbler server'
    New-Shortcut (Join-Path $menu 'Stop Nibbler.lnk') (Join-Path $TargetFull 'Stop Nibbler.cmd') 'Stop the Nibbler server'
    New-Shortcut (Join-Path $menu 'Uninstall Nibbler.lnk') (Join-Path $TargetFull 'Uninstall Nibbler.cmd') 'Remove Nibbler'
    $urlIcon = if (Test-Path -LiteralPath $Icon) { "IconFile=$Icon`r`nIconIndex=0`r`n" } else { '' }
    Write-Text (Join-Path $menu 'Nibbler Dashboard.url') (("[InternetShortcut]`r`nURL={0}`r`n" -f $dashboard) + $urlIcon)
    Say "  Start Menu > Nibbler: Start Nibbler, Stop Nibbler, Nibbler Dashboard, Uninstall Nibbler"
    if ($DesktopShortcuts -or (Ask '  Put Start Nibbler and Stop Nibbler on the desktop?' $false)) {
        $desk = [Environment]::GetFolderPath('Desktop')
        New-Shortcut (Join-Path $desk 'Start Nibbler.lnk') (Join-Path $TargetFull 'Start Nibbler.cmd') 'Start the Nibbler server'
        New-Shortcut (Join-Path $desk 'Stop Nibbler.lnk') (Join-Path $TargetFull 'Stop Nibbler.cmd') 'Stop the Nibbler server'
        Say "  Desktop: Start Nibbler, Stop Nibbler"
    }
}
# Start at sign-in: Windows PowerShell (always there) runs start-nibbler.ps1 without a window of its own; the server's
# window opens minimized. Not "Start Nibbler.cmd": it waits for a key at the end. A rerun keeps what was chosen before;
# -NoShortcuts leaves it as it is.
$startup = Join-Path ([Environment]::GetFolderPath('Startup')) 'Start Nibbler.lnk'
$startScript = Join-Path $TargetFull 'start-nibbler.ps1'
# only a shortcut that starts this installation counts (one of another installation is replaced only when the user
# says yes or gives -Autostart)
$hadAutostart = (Test-Path -LiteralPath $startup) -and
    ((New-Object -ComObject WScript.Shell).CreateShortcut($startup).Arguments.IndexOf("`"$startScript`"", [StringComparison]::OrdinalIgnoreCase) -ge 0)
$autostartOn = $hadAutostart
if ($Autostart -or (-not $NoShortcuts -and (Ask '  Start Nibbler when you sign in to Windows? It then holds about 29 GB of GPU memory.' $hadAutostart))) {
    $ps = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
    New-Shortcut $startup $ps 'Start the Nibbler server at sign-in' `
        ('-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "{0}" -Minimized' -f $startScript) 7
    $autostartOn = $true
    Say "  Starts when you sign in (minimized): $startup"
} elseif ($hadAutostart -and -not $NoShortcuts) {
    Remove-Item -LiteralPath $startup -Force
    $autostartOn = $false
    Say "  No longer starts when you sign in (removed $startup)"
}

# ---- Memory: the server's own plan ----------------------------------------------------------------------------------
# The installed nibbler.exe --plan with the settings: the check of the GPU share against the RAM left to Windows again,
# with what this installation needs; without an answer the check's estimate stands. Not while a Nibbler runs: it
# holds that memory itself.
$MemoryWarn = $false
if ($Bad.Count -eq 0) {
    Say ''
    Say 'Memory' White
    $nibblers = @(Get-Process nibbler -ErrorAction SilentlyContinue)
    if ($nibblers.Count) {
        Say ("  [ok]   not checked while Nibbler runs (PID {0}); the server checks it at every start" -f $nibblers[0].Id) Green
    } else {
        $r = Invoke-NibblerPlan $exeTo (Get-PlanArguments $settings $ModelsDir)
        $from = 'nibbler.exe --plan'
        if ($r.Plan) { $verdict = Get-PlanVerdict $r.Plan }
        else { $from = "estimate (nibbler.exe --plan: $($r.Why))"; $verdict = $MemoryCheck }
        if ($verdict -and $verdict.Warn) {
            Say ("  [warn] {0}: {1}" -f $from, $verdict.Value) Yellow
            Say ("         fix: {0}" -f $verdict.Fix) Yellow
            $MemoryWarn = $true
        } elseif ($verdict) { Say ("  [ok]   {0}: {1}" -f $from, $verdict.Value) Green }
        else { Say "  note   not checked: $from" }
    }
}

# ---- Done ---------------------------------------------------------------------------------------------------------
Say ''
if ($Bad.Count) {
    Say ("{0} model file(s) are missing or wrong: {1}" -f $Bad.Count, ($Bad -join ', ')) Red
    Say 'Run the installer again to retry: finished files are kept, and downloads resume.' Yellow
    if ($ModelFolderChanged -and $ModelFolder) { Say ('The model folder {0} is kept in settings.json; the copy in the install folder was not removed.' -f $ModelFolder) Yellow }
    exit 1
}
Say ("Nibbler is installed in {0} ({1} model files kept, {2} fetched)." -f $TargetFull, $counts.kept, $counts.got) Green
if ($ModelFolder) { Say ("The checkpoint is read from {0}." -f $ModelFolder) Green }
Say ("Start it: Start Menu > Nibbler > Start Nibbler, or `"{0}`". Dashboard: {1}" -f (Join-Path $TargetFull 'Start Nibbler.cmd'), $dashboard)
if ($listen -in '0.0.0.0', '::') {
    $lan = Get-LanAddress
    if ($lan) { Say ("From other machines: http://{0}:{1}/" -f $lan, $settings.port) }
}
if (-not $settings.apiKey -and $listen -notin '', 'localhost', '::1' -and -not $listen.StartsWith('127.')) {
    Say 'No API key is set: anyone on your network can use this server. Set "apiKey" in settings.json.' Yellow
}
if ($autostartOn) { Say 'It also starts by itself when you sign in to Windows (its window opens minimized).' }
if ($MemoryWarn) { Say 'Before you start it: fix the memory warning above (the GPU share in the NVIDIA app), or Nibbler may not start.' Yellow }
exit 0
