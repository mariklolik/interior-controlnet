from pathlib import Path
import sys
import pymupdf
from PIL import Image
from scripts.publication.stats import paper


def review(pdf,out):
    with pymupdf.open(pdf) as doc:
        print('pages',len(doc),'links',sum(len(p.get_links()) for p in doc))
        for i,p in enumerate(doc):
            text=p.get_text()
            assert not any(v in text for v in ['@@','�','undefined','Lorem ipsum','/home/','/Users/'])
            page=p.get_pixmap(matrix=pymupdf.Matrix(.70,.70))
            if not i%6:
                sheet=Image.new('RGB',(3*(page.width+6),2*(page.height+6)),'#cad7de')
            sheet.paste(Image.frombytes('RGB',(page.width,page.height),page.samples),
                        (i%3*(page.width+6),i%6//3*(page.height+6)))
            if i%6==5 or i+1==len(doc):
                sheet.save(out/f'review{i//6}.jpg',quality=93)
            print(i+1,len(text),text.split('\n')[2][:35])


if __name__=='__main__':
    review(Path(sys.argv[1]) if len(sys.argv)>1 else paper/'interior.pdf',paper.parent/'_system')
