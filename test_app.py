from streamlit.testing.v1 import AppTest
a=AppTest.from_file('app.py',default_timeout=60).run()
a.text_area[0].set_value('Please review the meeting schedule')
a.button[0].click().run()
assert not a.exception and a.metric
print(a.metric[0].value)
a.radio[0].set_value('URL').run()
a.text_input[0].set_value('https://example.org/login')
a.button[0].click().run()
assert not a.exception and a.metric
print(a.metric[0].value)

