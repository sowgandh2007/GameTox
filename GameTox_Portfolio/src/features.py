"""Rule-based spelling normalization, preserving raw features in parallel."""
import re
import unicodedata
LEET=str.maketrans({'4':'a','3':'e','1':'i','0':'o','5':'s','7':'t','@':'a','$':'s'})
def normalize(text):
    text=unicodedata.normalize('NFKC',str(text).lower().strip())
    text=re.sub(r'(?<!\w)(?:[a-z0-9][.\-_*]){2,}[a-z0-9](?!\w)',lambda m:re.sub(r'[.\-_*]','',m.group()),text)
    text=re.sub(r'[a-z0-9@$]+',lambda m:m.group().translate(LEET) if re.search('[a-z]',m.group()) else m.group(),text)
    return re.sub(r'([a-z])\1{2,}',r'\1\1',text)
