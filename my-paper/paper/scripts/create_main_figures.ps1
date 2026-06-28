$ErrorActionPreference = "Stop"

Add-Type -AssemblyName System.Drawing

$Paper = Split-Path -Parent $PSScriptRoot
$Root = Split-Path -Parent (Split-Path -Parent $Paper)
$Pic = Join-Path $Paper "pic"
New-Item -ItemType Directory -Force -Path $Pic | Out-Null

function New-Canvas($width, $height) {
    $bmp = New-Object System.Drawing.Bitmap($width, $height)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.Clear([System.Drawing.Color]::White)
    return @($bmp, $g)
}

function Pen($hex, $width = 1.0) {
    return New-Object System.Drawing.Pen([System.Drawing.ColorTranslator]::FromHtml($hex), $width)
}

function Brush($hex) {
    return New-Object System.Drawing.SolidBrush([System.Drawing.ColorTranslator]::FromHtml($hex))
}

function Draw-Text($g, $text, $x, $y, $size = 9, $style = "Regular", $color = "#222222") {
    $fontStyle = [System.Drawing.FontStyle]::$style
    $font = New-Object System.Drawing.Font("Arial", $size, $fontStyle)
    $g.DrawString($text, $font, (Brush $color), [float]$x, [float]$y)
    $font.Dispose()
}

function Draw-Axes($g, $x, $y, $w, $h, $title, $xlab, $ylab) {
    $axisPen = Pen "#343a40" 1.1
    $gridPen = Pen "#e5e8ef" 1
    for ($i = 1; $i -lt 5; $i++) {
        $yy = $y + $h - ($i * $h / 5.0)
        $g.DrawLine($gridPen, $x, $yy, $x + $w, $yy)
    }
    $g.DrawLine($axisPen, $x, $y + $h, $x + $w, $y + $h)
    $g.DrawLine($axisPen, $x, $y, $x, $y + $h)
    Draw-Text $g $title ($x - 4) ($y - 31) 10 Bold
    if ($xlab) { Draw-Text $g $xlab ($x + $w / 2 - 55) ($y + $h + 28) 8 Regular "#333333" }
    if ($ylab) {
        $state = $g.Save()
        $g.TranslateTransform($x - 44, $y + $h / 2 + 45)
        $g.RotateTransform(-90)
        Draw-Text $g $ylab 0 0 8 Regular "#333333"
        $g.Restore($state)
    }
    $axisPen.Dispose()
    $gridPen.Dispose()
}

function SX($x, $min, $max, $left, $width) {
    return $left + (($x - $min) / ($max - $min)) * $width
}

function SY($y, $min, $max, $top, $height) {
    return $top + $height - (($y - $min) / ($max - $min)) * $height
}

function Draw-LineSeries($g, $xs, $ys, $xmin, $xmax, $ymin, $ymax, $left, $top, $width, $height, $color, $marker) {
    $pen = Pen $color 2.2
    for ($i = 1; $i -lt $xs.Count; $i++) {
        $x1 = SX $xs[$i-1] $xmin $xmax $left $width
        $y1 = SY $ys[$i-1] $ymin $ymax $top $height
        $x2 = SX $xs[$i] $xmin $xmax $left $width
        $y2 = SY $ys[$i] $ymin $ymax $top $height
        $g.DrawLine($pen, $x1, $y1, $x2, $y2)
    }
    $brush = Brush $color
    for ($i = 0; $i -lt $xs.Count; $i++) {
        $cx = SX $xs[$i] $xmin $xmax $left $width
        $cy = SY $ys[$i] $ymin $ymax $top $height
        if ($marker -eq "square") {
            $g.FillRectangle($brush, $cx - 4, $cy - 4, 8, 8)
        } else {
            $g.FillEllipse($brush, $cx - 4, $cy - 4, 8, 8)
        }
    }
    $pen.Dispose()
    $brush.Dispose()
}

function Make-CleanReliabilityFigure {
    $canvas = New-Canvas 1800 820
    $bmp = $canvas[0]
    $g = $canvas[1]

    $blue = "#4c78a8"; $orange = "#f58518"; $green = "#54a24b"; $purple = "#b279a2"; $red = "#e45756"
    $panels = @(
        @(120, 145, 680, 460),
        @(1010, 145, 620, 460)
    )

    # A. scatter
    $p = $panels[0]; Draw-Axes $g $p[0] $p[1] $p[2] $p[3] "A. Similar clean W-F1, different ECE" "Clean W-F1 (%)" "Clean ECE (%)"
    $pts = @(
        @(65.44,24.32,"M3Net",$blue, 10, -10),
        @(65.85,15.65,"CMERC",$orange, 10, -9),
        @(66.60,3.94,"CAST strict",$green, 12, -21),
        @(66.60,3.87,"CAST + CIR",$purple, 12, 3)
    )
    foreach ($pt in $pts) {
        $cx = SX $pt[0] 64.8 66.9 $p[0] $p[2]; $cy = SY $pt[1] 0 25 $p[1] $p[3]
        $g.FillEllipse((Brush $pt[3]), $cx - 8, $cy - 8, 16, 16)
        Draw-Text $g $pt[2] ($cx + $pt[4]) ($cy + $pt[5]) 8 Regular
    }
    foreach ($tick in 0,5,10,15,20,25) {
        $yy = SY $tick 0 25 $p[1] $p[3]
        Draw-Text $g "$tick" ($p[0] - 30) ($yy - 8) 7 Regular "#555555"
    }

    # B. CIR-damp trade-off without mixing metric scales.
    $p = $panels[1]; Draw-Axes $g $p[0] $p[1] $p[2] $p[3] "B. CIR-damp lowers seen ECE; W-F1 is unchanged" "" "Seen ECE (%)"
    $strictEce = 12.79; $dampEce = 5.76
    $barW = 120
    $x1 = $p[0] + 135; $x2 = $p[0] + 365
    foreach ($entry in @(@($x1, $strictEce, "CAST strict", $green), @($x2, $dampEce, "CAST + CIR-damp", $purple))) {
        $bh = ($entry[1] / 18.0) * $p[3]
        $g.FillRectangle((Brush $entry[3]), $entry[0], $p[1] + $p[3] - $bh, $barW, $bh)
        Draw-Text $g ("{0:N1}%" -f $entry[1]) ($entry[0] + 26) ($p[1] + $p[3] - $bh - 26) 10 Bold $entry[3]
        Draw-Text $g $entry[2] ($entry[0] - 6) ($p[1] + $p[3] + 10) 8 Regular
    }
    Draw-Text $g "Seen W-F1 stays 56.68% in both rows" ($p[0] + 130) ($p[1] + 42) 11 Bold $green
    Draw-Text $g "Binary CIR@0 stays near 45.9% under the fixed manifest" ($p[0] + 130) ($p[1] + 74) 9 Regular "#555555"

    $path = Join-Path $Pic "figure3_clean_reliability.png"
    $bmp.Save($path, [System.Drawing.Imaging.ImageFormat]::Png)
    $g.Dispose(); $bmp.Dispose()
}

function Make-BoundaryFigure {
    $canvas = New-Canvas 1800 820
    $bmp = $canvas[0]
    $g = $canvas[1]

    $blue = "#4c78a8"; $orange = "#f58518"; $green = "#54a24b"; $red = "#e45756"
    $panels = @(
        @(120, 145, 680, 460),
        @(1010, 145, 620, 460)
    )

    # A. grouped bars
    $p = $panels[0]; Draw-Axes $g $p[0] $p[1] $p[2] $p[3] "A. Held-out semantic conflicts remain difficult" "" "Held-out W-F1 (%)"
    $groups = @("Context","Emotion-opposite","Multi-modal")
    $m3 = @(47.89,38.63,26.33); $cm = @(49.84,38.63,25.59); $ca = @(49.80,38.53,25.18)
    for ($i=0; $i -lt 3; $i++) {
        $base = $p[0] + 95 + $i * 190
        $vals = @($m3[$i], $cm[$i], $ca[$i]); $cols = @($blue,$orange,$green)
        for ($j=0; $j -lt 3; $j++) {
            $bh = (($vals[$j] - 20) / 35.0) * $p[3]
            $x = $base + $j * 36
            $g.FillRectangle((Brush $cols[$j]), $x, $p[1] + $p[3] - $bh, 28, $bh)
        }
        Draw-Text $g $groups[$i] ($base - 6) ($p[1] + $p[3] + 8) 8 Regular
    }
    Draw-Text $g "M3Net" ($p[0] + 420) ($p[1] + 20) 8 Regular $blue
    Draw-Text $g "CMERC" ($p[0] + 495) ($p[1] + 20) 8 Regular $orange
    Draw-Text $g "CAST" ($p[0] + 575) ($p[1] + 20) 8 Regular $green

    # B. gate sweep
    $p = $panels[1]; Draw-Axes $g $p[0] $p[1] $p[2] $p[3] "B. Conservative gates buy precision at recall cost" "Gate threshold theta" "Rate (%)"
    $theta = @(0.50,0.65,0.75,0.85)
    Draw-LineSeries $g $theta @(100,92.80,0.77,0) 0.50 0.85 0 105 $p[0] $p[1] $p[2] $p[3] $red "circle"
    Draw-LineSeries $g $theta @(57.55,57.82,95.18,100) 0.50 0.85 0 105 $p[0] $p[1] $p[2] $p[3] $green "square"
    Draw-LineSeries $g $theta @(100,97.55,29.39,22.15) 0.50 0.85 0 105 $p[0] $p[1] $p[2] $p[3] $blue "circle"
    Draw-Text $g "Clean false alarm" ($p[0] + 25) ($p[1] + 24) 8 Regular $red
    Draw-Text $g "Source precision" ($p[0] + 25) ($p[1] + 50) 8 Regular $green
    Draw-Text $g "Intervention recall" ($p[0] + 25) ($p[1] + 76) 8 Regular $blue

    $path = Join-Path $Pic "figure5_boundaries.png"
    $bmp.Save($path, [System.Drawing.Imaging.ImageFormat]::Png)
    $g.Dispose(); $bmp.Dispose()
}

function Load-Rows($path) {
    $map = @{}
    Get-Content $path | ForEach-Object {
        if ($_ -ne "") {
            $row = $_ | ConvertFrom-Json
            $map["$($row.dialogue_id)::$($row.utterance_id)"] = $row
        }
    }
    return $map
}

function Get-Deltas($runDir) {
    $cleanPath = Join-Path $runDir "clean.jsonl"
    $pertPath = Join-Path $runDir "seen_conflict.jsonl"
    if (-not (Test-Path $cleanPath)) { $cleanPath = Join-Path $runDir "test_clean.jsonl" }
    if (-not (Test-Path $pertPath)) { $pertPath = Join-Path $runDir "test_seen_conflict.jsonl" }
    $clean = Load-Rows $cleanPath
    $pert = Load-Rows $pertPath
    $all = New-Object System.Collections.Generic.List[double]
    $same = New-Object System.Collections.Generic.List[double]
    foreach ($key in $pert.Keys) {
        if ($clean.ContainsKey($key)) {
            $delta = [double]$pert[$key].confidence_cal - [double]$clean[$key].confidence_cal
            $all.Add($delta)
            if ([int]$pert[$key].pred -eq [int]$clean[$key].pred) { $same.Add($delta) }
        }
    }
    return @($all.ToArray(), $same.ToArray())
}

function Summarize($arr) {
    $pos = @($arr | Where-Object { $_ -gt 0 }).Count / [double]$arr.Count
    $sorted = @($arr | Sort-Object)
    return @{
        n = $arr.Count
        positive_rate = $pos
        median = $sorted[[int]([Math]::Floor(($sorted.Count - 1) * 0.5))]
    }
}

function Make-ConfidenceFigure {
    $strict = Get-Deltas (Join-Path $Paper "revision_runs\eval_cast_strict_fixed_seen")
    $damp = Get-Deltas (Join-Path $Paper "revision_runs\eval_cast_cirdamp_fixed_seen")
    $strictAll = $strict[0]; $strictSame = $strict[1]; $dampAll = $damp[0]; $dampSame = $damp[1]

    $canvas = New-Canvas 1800 740
    $bmp = $canvas[0]; $g = $canvas[1]
    $green = "#54a24b"; $purple = "#b279a2"; $dark = "#3f4652"

    $p1 = @(120, 100, 690, 430); $p2 = @(1010, 100, 620, 430)
    Draw-Axes $g $p1[0] $p1[1] $p1[2] $p1[3] "A. Paired confidence shift, all seen interventions" "Delta confidence: perturbed - clean" "Count"
    $bins = @()
    for ($i=0; $i -le 28; $i++) { $bins += -0.35 + $i * 0.025 }
    $maxCount = 0
    foreach ($arr in @($strictAll, $dampAll)) {
        for ($i=0; $i -lt $bins.Count - 1; $i++) {
            $c = @($arr | Where-Object { $_ -ge $bins[$i] -and $_ -lt $bins[$i+1] }).Count
            if ($c -gt $maxCount) { $maxCount = $c }
        }
    }
    for ($i=0; $i -lt $bins.Count - 1; $i++) {
        $c1 = @($strictAll | Where-Object { $_ -ge $bins[$i] -and $_ -lt $bins[$i+1] }).Count
        $c2 = @($dampAll | Where-Object { $_ -ge $bins[$i] -and $_ -lt $bins[$i+1] }).Count
        $x = SX $bins[$i] -0.35 0.35 $p1[0] $p1[2]
        $bw = (($bins[$i+1] - $bins[$i]) / 0.70) * $p1[2]
        $h1 = ($c1 / [double]$maxCount) * $p1[3]
        $h2 = ($c2 / [double]$maxCount) * $p1[3]
        $b1 = Brush $green; $b2 = Brush $purple
        $g.FillRectangle($b1, $x, $p1[1] + $p1[3] - $h1, $bw * 0.48, $h1)
        $g.FillRectangle($b2, $x + $bw * 0.50, $p1[1] + $p1[3] - $h2, $bw * 0.48, $h2)
        $b1.Dispose(); $b2.Dispose()
    }
    $zeroX = SX 0 -0.35 0.35 $p1[0] $p1[2]
    $g.DrawLine((Pen $dark 1.5), $zeroX, $p1[1], $zeroX, $p1[1] + $p1[3])
    Draw-Text $g "CAST strict" ($p1[0] + 440) ($p1[1] + 25) 8 Regular $green
    Draw-Text $g "CAST + CIR-damp" ($p1[0] + 440) ($p1[1] + 52) 8 Regular $purple

    Draw-Axes $g $p2[0] $p2[1] $p2[2] $p2[3] "B. Unchanged labels can still gain confidence" "Delta confidence for unchanged predictions" "CDF"
    foreach ($series in @(@($strictSame,$green), @($dampSame,$purple))) {
        $arr = @($series[0] | Sort-Object)
        $color = $series[1]
        $pen = Pen $color 2.5
        for ($i=1; $i -lt $arr.Count; $i++) {
            $x1 = SX $arr[$i-1] -0.35 0.35 $p2[0] $p2[2]
            $y1 = SY (($i) / [double]$arr.Count) 0 1 $p2[1] $p2[3]
            $x2 = SX $arr[$i] -0.35 0.35 $p2[0] $p2[2]
            $y2 = SY (($i+1) / [double]$arr.Count) 0 1 $p2[1] $p2[3]
            $g.DrawLine($pen, $x1, $y1, $x2, $y2)
        }
        $pen.Dispose()
    }
    $zeroX = SX 0 -0.35 0.35 $p2[0] $p2[2]
    $g.DrawLine((Pen $dark 1.5), $zeroX, $p2[1], $zeroX, $p2[1] + $p2[3])
    Draw-Text $g "Strict unchanged: 46.57% positive" ($p2[0] + 250) ($p2[1] + 295) 8 Regular $green
    Draw-Text $g "CIR-damp unchanged: 46.33% positive" ($p2[0] + 250) ($p2[1] + 322) 8 Regular $purple

    $path = Join-Path $Pic "figure4_confidence_shift.png"
    $bmp.Save($path, [System.Drawing.Imaging.ImageFormat]::Png)
    $g.Dispose(); $bmp.Dispose()

    $stats = @{
        strict_all = Summarize $strictAll
        strict_unchanged_prediction = Summarize $strictSame
        damp_all = Summarize $dampAll
        damp_unchanged_prediction = Summarize $dampSame
    }
    $stats | ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 (Join-Path $Pic "figure4_confidence_shift_stats.json")
}

Make-CleanReliabilityFigure
Make-BoundaryFigure
Make-ConfidenceFigure
