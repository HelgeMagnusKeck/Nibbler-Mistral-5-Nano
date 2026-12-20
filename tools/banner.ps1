# Prints Nibbler's banner at the top of the server window, like a login banner: the block-letter word and the tagline
# in the console's own text colour (pure text, no picture), plus one line about this server.
# Plain ASCII source (glyphs from code points), so Windows PowerShell 5.1 reads it too.
#   banner.ps1 [-Info 'text']
param([string]$Info = '')

$E = [char]27
# The word with placeholders: # full block, 7 and F the upper corners, J and L the lower ones, | and = the lines.
$Logo = @(
    '###7   ##7 ##7 ######7  ######7  ##7      #######7 ######7 '
    '####7  ##| ##| ##F==##7 ##F==##7 ##|      ##F====J ##F==##7'
    '##F##7 ##| ##| ######FJ ######FJ ##|      #####7   ######FJ'
    '##|L##7##| ##| ##F==##7 ##F==##7 ##|      ##F==J   ##F==##7'
    '##| L####| ##| ######FJ ######FJ #######7 #######7 ##|  ##|'
    'L=J  L===J L=J L=====J  L=====J  L======J L======J L=J  L=J'
)
$Glyph = @{ '#' = [string][char]0x2588; '7' = [string][char]0x2557; 'F' = [string][char]0x2554; 'J' = [string][char]0x255D
            'L' = [string][char]0x255A; '|' = [string][char]0x2551; '=' = [string][char]0x2550; ' ' = ' ' }

function Fg([string]$Hex) { "$E[38;2;$([Convert]::ToInt32($Hex.Substring(0, 2), 16));$([Convert]::ToInt32($Hex.Substring(2, 2), 16));$([Convert]::ToInt32($Hex.Substring(4, 2), 16))m" }
function Draw([string]$Row, [hashtable]$Map) { $s = ''; foreach ($ch in $Row.ToCharArray()) { $s += $Map[[string]$ch] }; $s }

# One colour: the console's own text colour for the word and the tagline (white on the usual dark window, and still
# readable on a light one), the brand's secondary grey for the facts.
$Reset = "$E[0m"; $Dim = Fg '9c9c9c'
$out = [Text.StringBuilder]::new()
[void]$out.AppendLine()
foreach ($row in $Logo) { [void]$out.AppendLine('  ' + (Draw $row $Glyph).TrimEnd() + $Reset) }
[void]$out.AppendLine()
[void]$out.AppendLine('  streams 4-bit weights at memory speed')
[void]$out.AppendLine('  ' + $Dim + 'Qwen4-35B-A3B  NVFP4  DFlash 2  C++ & CUDA' + $Reset)
if ($Info) { [void]$out.AppendLine(); [void]$out.AppendLine("  $Dim$Info$Reset") }
[void]$out.AppendLine()
[Console]::Write($Reset + $out.ToString())
