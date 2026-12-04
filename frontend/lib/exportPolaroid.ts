import { speciesIconUrl } from '@/lib/species';

export interface PolaroidExportOptions {
    speciesName: string;
    scientificName?: string;
    imageUrl?: string;
    stamp: string;
    dateLabel: string;
    season: string;
    timeOfDay: string;
    rarityTier?: string;
    statusLabel: string;
    rareLocation?: boolean;
    rareSeason?: boolean;
    note?: string;
}

function loadImage(src: string): Promise<HTMLImageElement> {
    return new Promise((resolve, reject) => {
        const img = new Image();
        img.crossOrigin = 'anonymous';
        img.onload = () => resolve(img);
        img.onerror = () => reject(new Error(`Failed to load ${src}`));
        img.src = src;
    });
}

function drawRoundedRect(
    ctx: CanvasRenderingContext2D,
    x: number,
    y: number,
    w: number,
    h: number,
    r: number
) {
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, r);
    ctx.closePath();
}

function drawPill(
    ctx: CanvasRenderingContext2D,
    x: number,
    y: number,
    text: string,
    bg: string,
    fg: string,
    border = '#162A20'
): number {
    ctx.font = '700 21px ui-monospace, SFMono-Regular, Menlo, monospace';
    const textW = ctx.measureText(text).width;
    const padX = 18;
    const pillW = textW + padX * 2;
    const pillH = 38;

    drawRoundedRect(ctx, x, y, pillW, pillH, 19);
    ctx.fillStyle = bg;
    ctx.fill();
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = border;
    ctx.stroke();

    ctx.fillStyle = fg;
    ctx.textBaseline = 'middle';
    ctx.fillText(text, x + padX, y + pillH / 2 + 1);
    return pillW;
}

export async function downloadPolaroidSouvenir(
    opts: PolaroidExportOptions
): Promise<'shared' | 'downloaded'> {
    const W = 1080;
    const H = 1350;
    const canvas = document.createElement('canvas');
    canvas.width = W;
    canvas.height = H;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Canvas unavailable');

    // Warm linen backdrop
    ctx.fillStyle = '#EAE3D2';
    ctx.fillRect(0, 0, W, H);

    // Subtle Field Press dot pattern
    ctx.fillStyle = 'rgba(22, 42, 32, 0.08)';
    for (let gx = 24; gx < W; gx += 32) {
        for (let gy = 24; gy < H; gy += 32) {
            ctx.beginPath();
            ctx.arc(gx, gy, 1.5, 0, Math.PI * 2);
            ctx.fill();
        }
    }

    // Offset hard shadow behind Polaroid card
    const cardX = 60;
    const cardY = 56;
    const cardW = W - 120;
    const cardH = H - 112;
    drawRoundedRect(ctx, cardX + 12, cardY + 12, cardW, cardH, 32);
    ctx.fillStyle = '#162A20';
    ctx.fill();

    // Cream Parchment Polaroid Card
    drawRoundedRect(ctx, cardX, cardY, cardW, cardH, 32);
    ctx.fillStyle = '#FBF8F1';
    ctx.fill();
    ctx.lineWidth = 5;
    ctx.strokeStyle = '#162A20';
    ctx.stroke();

    // Photo Well
    const photoX = cardX + 38;
    const photoY = cardY + 38;
    const photoW = cardW - 76;
    const photoH = 820;

    drawRoundedRect(ctx, photoX, photoY, photoW, photoH, 22);
    ctx.fillStyle = '#162A20';
    ctx.fill();

    let photoImg: HTMLImageElement | null = null;
    const fallbackUrl = speciesIconUrl(opts.speciesName);
    try {
        photoImg = await loadImage(opts.imageUrl || fallbackUrl);
    } catch {
        try {
            photoImg = await loadImage(fallbackUrl);
        } catch {
            photoImg = null;
        }
    }

    if (photoImg) {
        ctx.save();
        drawRoundedRect(ctx, photoX + 4, photoY + 4, photoW - 8, photoH - 8, 18);
        ctx.clip();

        const isFallback = !opts.imageUrl;
        if (isFallback) {
            ctx.fillStyle = '#F7F3E8';
            ctx.fillRect(photoX, photoY, photoW, photoH);
            const scale = Math.min(
                (photoW * 0.72) / photoImg.width,
                (photoH * 0.72) / photoImg.height
            );
            const dw = photoImg.width * scale;
            const dh = photoImg.height * scale;
            ctx.drawImage(
                photoImg,
                photoX + (photoW - dw) / 2,
                photoY + (photoH - dh) / 2,
                dw,
                dh
            );
        } else {
            const scale = Math.max(photoW / photoImg.width, photoH / photoImg.height);
            const dw = photoImg.width * scale;
            const dh = photoImg.height * scale;
            ctx.drawImage(
                photoImg,
                photoX + (photoW - dw) / 2,
                photoY + (photoH - dh) / 2,
                dw,
                dh
            );
        }
        ctx.restore();
    }

    // Re-stroke crisp photo frame border
    drawRoundedRect(ctx, photoX, photoY, photoW, photoH, 22);
    ctx.lineWidth = 4;
    ctx.strokeStyle = '#162A20';
    ctx.stroke();

    // Dashed Polaroid divider
    const metaY = photoY + photoH + 34;
    ctx.save();
    ctx.setLineDash([8, 8]);
    ctx.beginPath();
    ctx.moveTo(photoX, metaY);
    ctx.lineTo(photoX + photoW, metaY);
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = 'rgba(22, 42, 32, 0.25)';
    ctx.stroke();
    ctx.restore();

    // Species Common Name + Scientific Name
    ctx.textBaseline = 'top';
    ctx.fillStyle = '#162A20';
    ctx.font = '800 54px Georgia, "Times New Roman", serif';
    ctx.fillText(opts.speciesName, photoX, metaY + 22, photoW - 220);

    // Date & Season on top-right
    ctx.textAlign = 'right';
    ctx.font = '700 24px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillStyle = '#162A20';
    ctx.fillText(opts.dateLabel, photoX + photoW, metaY + 28);
    ctx.font = '700 20px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillStyle = '#5A655E';
    ctx.fillText(`${opts.season} · ${opts.timeOfDay}`, photoX + photoW, metaY + 60);
    ctx.textAlign = 'left';

    if (opts.scientificName) {
        ctx.font = 'italic 700 24px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = '#C84B31';
        ctx.fillText(opts.scientificName, photoX, metaY + 84, photoW - 220);
    }

    // Terracotta Passport Stamp
    ctx.font = '800 22px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillStyle = '#C84B31';
    ctx.fillText(
        `STAMPED: ${opts.stamp.toUpperCase()}`,
        photoX,
        metaY + 124,
        photoW
    );

    // Collector Stamp Pills Row
    let pillX = photoX;
    const pillY = metaY + 168;
    const gap = 12;

    const tierLabel = (opts.rarityTier || 'ABUNDANT').toUpperCase();
    pillX += drawPill(ctx, pillX, pillY, tierLabel, '#F4DE9B', '#162A20') + gap;
    pillX +=
        drawPill(
            ctx,
            pillX,
            pillY,
            opts.statusLabel.toUpperCase(),
            opts.statusLabel.toLowerCase() === 'invasive' ? '#C84B31' : '#234733',
            '#FBF8F1'
        ) + gap;

    if (opts.rareLocation) {
        pillX +=
            drawPill(ctx, pillX, pillY, 'RARE LOCATION', '#F5DFD8', '#A83820', '#C84B31') +
            gap;
    }
    if (opts.rareSeason && pillX < photoX + photoW - 180) {
        drawPill(ctx, pillX, pillY, 'RARE SEASON', '#F4DE9B', '#7A4B08');
    }

    // Optional personal note line
    if (opts.note && opts.note.trim()) {
        ctx.font = 'italic 600 22px Georgia, serif';
        ctx.fillStyle = '#162A20';
        const trimmed = opts.note.trim().replace(/\s+/g, ' ');
        const displayNote =
            trimmed.length > 62 ? `"${trimmed.slice(0, 59)}..."` : `"${trimmed}"`;
        ctx.fillText(displayNote, photoX, pillY + 56, photoW);
    }

    // Footer Seal with Pika Mascot + rustle.life
    const footerY = cardY + cardH - 70;
    try {
        const pika = await loadImage('/mascot/pika-face-friendly.png');
        ctx.drawImage(pika, photoX, footerY - 8, 46, 46);
    } catch {}

    ctx.textBaseline = 'middle';
    ctx.font = '800 24px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillStyle = '#162A20';
    ctx.fillText('rustle.life', photoX + 58, footerY + 15);

    ctx.textAlign = 'right';
    ctx.font = '700 19px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillStyle = '#5A655E';
    ctx.fillText('POWERED BY OOGWAY', photoX + photoW, footerY + 15);
    ctx.textAlign = 'left';

    const blob = await new Promise<Blob>((resolve, reject) =>
        canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('PNG export failed'))), 'image/png')
    );

    const slug = opts.speciesName.toLowerCase().replace(/[^a-z0-9]+/g, '_');
    const filename = `rustle-${slug}.png`;
    const file = new File([blob], filename, { type: 'image/png' });

    if (
        typeof navigator !== 'undefined' &&
        'canShare' in navigator &&
        typeof navigator.canShare === 'function' &&
        navigator.canShare({ files: [file] }) &&
        typeof navigator.share === 'function'
    ) {
        try {
            await navigator.share({
                files: [file],
                title: `${opts.speciesName} — rustle.life`,
            });
            return 'shared';
        } catch (err) {
            if (err instanceof Error && err.name === 'AbortError') {
                return 'downloaded';
            }
        }
    }

    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
    return 'downloaded';
}
