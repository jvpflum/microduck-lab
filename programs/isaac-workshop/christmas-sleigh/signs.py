# The painted signs on the train. Run anywhere with Pillow: python signs.py OUT_FOLDER BOLD_SERIF_FONT.ttf
import sys
from PIL import Image,ImageDraw,ImageFont
for n,t,w,h,bg,fs in(('sign_npe','NORTH POLE EXPRESS',1580,380,(25,129,79),112),('sign_noel','N O E L',1200,240,(195,25,33),180),('sign_25','25',340,320,(25,129,79),240)):
    F=ImageFont.truetype(sys.argv[2],fs); i=Image.new('RGB',(w,h),bg); d=ImageDraw.Draw(i); b=d.textbbox((0,0),t,font=F); x,y=(w-b[2]-b[0])/2,(h-b[3]-b[1])/2
    d.text((x+4,y+5),t,font=F,fill=(20,20,8)); d.text((x,y),t,font=F,fill=(255,205,96)); i.save(sys.argv[1]+'/'+n+'.png')
