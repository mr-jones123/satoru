Output "demo/satoru-core.gif"

Set Shell "bash"
Set FontFamily "MesloLGS Nerd Font Mono"
Set FontSize 15
Set LineHeight 1.22
Set Width 1280
Set Height 720
Set Framerate 20
Set Theme "TokyoNight"
Set Padding 22
Set Margin 16
Set MarginFill "#0f111a"
Set BorderRadius 12
Set WindowBar Colorful
Set TypingSpeed 30ms

Hide
Type "set +m"
Enter
Type "export HF_HUB_DISABLE_PROGRESS_BARS=1"
Enter
Type "export SATORU_HOME=$(mktemp -d /tmp/satoru-demo-core.XXXXXX)"
Enter
Type "export SATORU_URL=http://127.0.0.1:17272"
Enter
Type "export PS1='\[\e[38;5;111m\]❯ \[\e[0m\]'"
Enter
Type "clear"
Enter
Sleep 400ms
Show

Type "# 1. Start Satoru locally (non-generative Qwen3-0.6B-8bit, 3-row sliced LM head)"
Enter
Sleep 400ms
Type "satoru start --port 17272 &"
Enter
Sleep 3.5s
Type ""
Enter
Sleep 300ms

Type "# 2. Session 1: commit initial facts & rules to append-only SQLite"
Enter
Sleep 400ms
Type "./demo/scripts/mcp-helper.sh seed-session-1"
Enter
Sleep 1.2s
Type "satoru recall billing-api --url $SATORU_URL"
Enter
Sleep 3.5s

Hide
Type "clear"
Enter
Sleep 300ms
Show

Type "# 3. Compare 4 candidate claims in one MLX prefill pass (~56 ms/pair, zero generation)"
Enter
Sleep 400ms
Type 'satoru check --url $SATORU_URL \'
Enter
Type '  "billing-api runs on port 8080" \'
Enter
Type '  "billing-api moved to port 9090" \'
Enter
Type '  "billing-api owner is Maya Lin" \'
Enter
Type '  "billing-api api_key=sk-ant-demo1234567890abcdef"'
Enter
Sleep 5.5s

Hide
Type "clear"
Enter
Sleep 300ms
Show

Type "# 4. Commit verified changes & inspect append-only SHA-256 hash chain"
Enter
Sleep 400ms
Type "./demo/scripts/mcp-helper.sh commit-session-2"
Enter
Sleep 1.5s
Type "satoru history billing-api --url $SATORU_URL"
Enter
Sleep 4.5s

Hide
Type 'pkill -f "satoru start --port 17272" 2>/dev/null || true; rm -rf "$SATORU_HOME"'
Enter
Sleep 400ms
