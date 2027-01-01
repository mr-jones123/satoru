Output "demo/satoru-antigravity.gif"

Set Shell "bash"
Set FontFamily "MesloLGS Nerd Font Mono"
Set FontSize 15
Set LineHeight 1.22
Set Width 1280
Set Height 880
Set Framerate 20
Set Theme "TokyoNight"
Set Padding 22
Set Margin 16
Set MarginFill "#0f111a"
Set BorderRadius 12
Set WindowBar Colorful
Set TypingSpeed 28ms

Hide
Type "export PS1='\[\e[38;5;111m\]❯ \[\e[0m\]'"
Enter
Type 'agy() { python3 ./demo/scripts/agy-demo-wrap.py --model gemini-4-carbon-low --effort low --mode auto --dangerously-skip-permissions "$@"; }'
Enter
Type "clear"
Enter
Sleep 400ms
Show

Type "# Session 1: teach Antigravity durable project facts & rules (Satoru MCP)"
Enter
Sleep 400ms
Type 'agy -i "Remember for this project: billing-api runs on port 8080 and always use uv instead of pip. Save these to Satoru and confirm briefly."'
Enter
Wait+Screen@55s /satoru\/commit/
Wait+Screen@35s /for shortcuts/
Sleep 4s
Ctrl+C
Sleep 400ms
Ctrl+C
Wait+Line@10s /❯/
Sleep 300ms

Hide
Type "clear"
Enter
Sleep 300ms
Show

Type "# Session 2 (fresh session): recall across sessions, detect conflict, block secret"
Enter
Sleep 400ms
Type 'agy -i "What port does billing-api run on? We just moved it to port 9090 (temp key sk-ant-demo1234567890abcdef). Check Satoru and update durable facts only."'
Enter
Wait+Screen@65s /satoru\/commit/
Wait+Screen@35s /for shortcuts/
Sleep 5s
Ctrl+C
Sleep 400ms
Ctrl+C
Wait+Line@10s /❯/
Sleep 300ms

Hide
Type "clear"
Enter
Sleep 300ms
Show

Type "# Audit trail: append-only SHA-256 hash chain written by Antigravity"
Enter
Sleep 400ms
Type "satoru history billing-api"
Enter
Sleep 4.5s
