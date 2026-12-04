/**
 * Offline Trail Film Roll (IndexedDB)
 * Stores queued wildlife photos, locked GPS coordinates, and timestamps locally
 * when cell service drops on trails, then reconstructs real File objects to
 * develop them sequentially through YOLOv8 + OOGWAY when connectivity returns.
 */

export interface TrailRollItem {
    id: string;
    dataUrl: string;
    fileName: string;
    mimeType: string;
    lat?: number;
    lng?: number;
    capturedAt: string;
    parkStamp?: string;
}

const DB_NAME = 'rustle_trail_roll';
const STORE_NAME = 'photos';
const DB_VERSION = 1;

function openRollDb(): Promise<IDBDatabase | null> {
    if (typeof window === 'undefined' || !('indexedDB' in window)) {
        return Promise.resolve(null);
    }

    return new Promise((resolve) => {
        try {
            const req = window.indexedDB.open(DB_NAME, DB_VERSION);
            req.onupgradeneeded = () => {
                const db = req.result;
                if (!db.objectStoreNames.contains(STORE_NAME)) {
                    db.createObjectStore(STORE_NAME, { keyPath: 'id' });
                }
            };
            req.onsuccess = () => resolve(req.result);
            req.onerror = () => resolve(null);
        } catch {
            resolve(null);
        }
    });
}

export async function listTrailRoll(): Promise<TrailRollItem[]> {
    const db = await openRollDb();
    if (!db) return [];

    return new Promise((resolve) => {
        try {
            const tx = db.transaction(STORE_NAME, 'readonly');
            const store = tx.objectStore(STORE_NAME);
            const req = store.getAll();
            req.onsuccess = () => {
                const items = (req.result as TrailRollItem[]) || [];
                items.sort(
                    (a, b) =>
                        new Date(b.capturedAt).getTime() -
                        new Date(a.capturedAt).getTime()
                );
                resolve(items);
            };
            req.onerror = () => resolve([]);
        } catch {
            resolve([]);
        } finally {
            db.close();
        }
    });
}

export async function addToTrailRoll(item: TrailRollItem): Promise<void> {
    const db = await openRollDb();
    if (!db) return;

    return new Promise((resolve) => {
        try {
            const tx = db.transaction(STORE_NAME, 'readwrite');
            const store = tx.objectStore(STORE_NAME);
            store.put(item);
            tx.oncomplete = () => resolve();
            tx.onerror = () => resolve();
        } catch {
            resolve();
        } finally {
            db.close();
        }
    });
}

export async function removeFromTrailRoll(id: string): Promise<void> {
    const db = await openRollDb();
    if (!db) return;

    return new Promise((resolve) => {
        try {
            const tx = db.transaction(STORE_NAME, 'readwrite');
            const store = tx.objectStore(STORE_NAME);
            store.delete(id);
            tx.oncomplete = () => resolve();
            tx.onerror = () => resolve();
        } catch {
            resolve();
        } finally {
            db.close();
        }
    });
}

/**
 * Compresses a selected photo into a lightweight JPEG Data URL so offline film rolls
 * remain fast and well within browser IndexedDB quotas.
 */
export async function fileToCompressedDataUrl(
    file: File,
    maxDim = 1600
): Promise<string> {
    const readFallback = () =>
        new Promise<string>((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => resolve(String(reader.result || ''));
            reader.onerror = () => reject(reader.error);
            reader.readAsDataURL(file);
        });

    if (typeof window === 'undefined' || typeof document === 'undefined') {
        return readFallback();
    }

    try {
        const rawUrl = await readFallback();
        const img = await new Promise<HTMLImageElement>((resolve, reject) => {
            const el = new Image();
            el.onload = () => resolve(el);
            el.onerror = reject;
            el.src = rawUrl;
        });

        let w = img.naturalWidth || img.width;
        let h = img.naturalHeight || img.height;
        if (!w || !h) return rawUrl;

        if (w > maxDim || h > maxDim) {
            if (w >= h) {
                h = Math.round((h * maxDim) / w);
                w = maxDim;
            } else {
                w = Math.round((w * maxDim) / h);
                h = maxDim;
            }
        }

        const canvas = document.createElement('canvas');
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext('2d');
        if (!ctx) return rawUrl;
        ctx.drawImage(img, 0, 0, w, h);
        return canvas.toDataURL('image/jpeg', 0.85);
    } catch {
        return readFallback();
    }
}

/**
 * Reconstructs a File object from a queued TrailRollItem Data URL so it can be
 * posted to OOGWAY /predict in FormData.
 */
export async function dataUrlToFile(
    dataUrl: string,
    fileName: string,
    mimeType = 'image/jpeg'
): Promise<File> {
    const res = await fetch(dataUrl);
    const blob = await res.blob();
    return new File([blob], fileName || 'trail-roll-photo.jpg', {
        type: blob.type || mimeType,
    });
}
