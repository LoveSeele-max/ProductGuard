"""Export literal, identical-coordinate crops of 008. No re-registration or postprocessing."""
from pathlib import Path
from shutil import copyfile

from PIL import Image, ImageDraw, ImageFont

from run_lines import BOX, OUT, REPORT, check, job


def main():
    args, image, row, ctl, whole, base = job()
    check(args, image, row, ctl, whole, base)
    ctl.reference.save(REPORT/"reference.png")
    copyfile(base/"raw.png", REPORT/"simple.png")
    copyfile(OUT/"raw.png", REPORT/"lines.png")
    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
    size = (4*(BOX[2]-BOX[0]), 4*(BOX[3]-BOX[1]))
    board = Image.new("RGB", (size[0]+182, 3*(size[1]+6)+6), "#edf2f7")
    draw = ImageDraw.Draw(board)
    title = ImageFont.truetype(str(font), 23, index=2) if font.exists() else None
    for i, (key, label) in enumerate([("reference","参考图"), ("simple","无保护"), ("lines","仅保护三行")]):
        with Image.open(REPORT/(key+".png")) as frame:
            patch = frame.convert("RGB").crop(BOX)
        y = 6+i*(size[1]+6)
        board.paste(patch.resize(size, Image.Resampling.BICUBIC), (176, y))
        draw.text((88, y+size[1]//2), label if title else key, font=title, anchor="mm", fill="#173c5d")
    board.save(REPORT/"compare.png")


if __name__ == "__main__":
    main()
