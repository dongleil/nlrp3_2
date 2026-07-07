path = 'D:/dll/NLRP3_2/src/evaluation/validation_report.py'
content = open(path, encoding='utf-8').read()
content = content.replace("'font.family':       'DejaVu Sans'", "'font.family':       'Microsoft YaHei'")
open(path, 'w', encoding='utf-8').write(content)
print('修复完成')
