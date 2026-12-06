from backend.app.services.chat import _extract_text, _parse

raw = [
    {
        "type": "text",
        "text": '{"answer": "Test response"}'
    }
]

txt = _extract_text(raw)

print("EXTRACTED:", txt)
print("PARSED:", _parse(txt))