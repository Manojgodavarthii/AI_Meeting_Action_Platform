import app

with open("test_22_18.txt", "r") as f:
    text = f.read()

print("Text:")
print(text)
print("\nDeadlines:")
print(app.extract_deadlines(text))
print("\nAction Items:")
print(app.extract_action_items(text))
