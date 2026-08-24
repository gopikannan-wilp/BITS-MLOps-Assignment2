from PIL import Image
from src.preprocess import preprocess_image

def test_preprocess_rgb_resize(tmp_path):
    p=tmp_path/"x.png"; Image.new("L",(50,100)).save(p)
    out=preprocess_image(str(p))
    assert out.size==(224,224)
    assert out.mode=="RGB"
