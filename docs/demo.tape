# BoltRoute demo, recorded with vhs (https://github.com/charmbracelet/vhs): open docs/demo.tape: no such file or directory
# Everything runs for real. Needs boltroute on PATH and the standard models downloaded (boltroute init).
# Corrections and config go to /tmp/boltroute-demo, so your own settings aren't touched.
Output "docs/demo.gif"

Set Shell "bash"
Set FontSize 15
Set Width 1100
Set Height 820
Set Padding 18
Set TypingSpeed 28ms
Set WindowBar Colorful

Hide
Type "export HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore BOLTROUTE_CONFIG=/tmp/boltroute-demo/config.json BOLTROUTE_FEEDBACK_FILE=/tmp/boltroute-demo/feedback.jsonl BOLTROUTE_MAX_TOKENS=320 PS1='\$ ' && cd /tmp && clear"
Enter
Sleep 500ms
Show

Type "boltroute init"
Sleep 400ms
Enter
Sleep 3s

Type "boltroute"
Sleep 300ms
Enter
Wait+Line@30s />\s*$/

Type "write a one-line python function that reverses a string"
Enter
Wait+Line@60s />\s*$/
Sleep 1.2s

Type "what is 15% of 240?"
Enter
Wait+Line@60s />\s*$/
Sleep 1.2s

Type "explain how neural networks learn"
Enter
Wait+Line@60s />\s*$/
Sleep 1s

Type "/wrong default"
Enter
Wait+Line@20s />\s*$/
Sleep 600ms

Type "how do neural networks learn?"
Enter
Wait+Line@60s />\s*$/
Sleep 1.2s

Type "/models"
Enter
Wait+Line@20s />\s*$/
Sleep 3s
