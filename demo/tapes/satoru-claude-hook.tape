Output "demo/satoru-claude-hook.gif"

Set Shell "bash"
Set FontFamily "MesloLGS Nerd Font Mono"
Set FontSize 15
Set LineHeight 1.22
Set Width 1280
Set Height 760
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
Type "export SATORU_HOME=$(mktemp -d /tmp/satoru-demo-hook.XXXXXX)"
Enter
Type "export SATORU_URL=http://127.0.0.1:17273"
Enter
Type "export TRANSCRIPT=$SATORU_HOME/claude-session.jsonl"
Enter
Type "satoru start --port 17273 > /dev/null 2>&1 &"
Enter
Type "./demo/scripts/mcp-helper.sh wait-health"
Enter
Type "./demo/scripts/claude-hook-helper.sh seed > /dev/null"
Enter
Type "./demo/scripts/claude-hook-helper.sh make-transcript $TRANSCRIPT"
Enter
Type "export PS1='\[\e[38;5;111m\]❯ \[\e[0m\]'"
Enter
Type "clear"
Enter
Sleep 400ms
Show

Type "# 1. Claude Code SessionEnd hook (hooks/hooks.json) catches abrupt session exits"
Enter
Sleep 400ms
Type "cat hooks/hooks.json"
Enter
Sleep 3s

Type "# 2. Session ends abruptly before commit -> hook scans Claude JSONL into pending_review"
Enter
Sleep 400ms
Type 'satoru remember --transcript "$TRANSCRIPT" --url $SATORU_URL'
Enter
Sleep 3s

Hide
Type "clear"
Enter
Sleep 300ms
Show

Type "# 3. Next session calls recall -> unreviewed diffs surface (main store stays untouched)"
Enter
Sleep 400ms
Type "satoru recall billing-api --url $SATORU_URL"
Enter
Sleep 5.5s

Hide
Type "clear"
Enter
Sleep 300ms
Show

Type "# 4. Session model approves verified changes and resolves pending review"
Enter
Sleep 400ms
Type "./demo/scripts/claude-hook-helper.sh resolve-pending"
Enter
Sleep 2s
Type "satoru history billing-api --url $SATORU_URL"
Enter
Sleep 4.5s

Hide
Type 'pkill -f "satoru start --port 17273" 2>/dev/null || true; rm -rf "$SATORU_HOME"'
Enter
Sleep 400ms
