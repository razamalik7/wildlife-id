import L from 'leaflet';

/**
 * Shared Field Press Pika location pin icon used wherever the user's own
 * position or selected sighting coordinate is plotted on Leaflet maps.
 */
export function createPikaLocationIcon(pulse = true): L.DivIcon {
    const pulseRing = pulse
        ? `<div style="
                position: absolute;
                width: 52px;
                height: 52px;
                background: rgba(200, 75, 49, 0.22);
                border: 1.5px solid rgba(200, 75, 49, 0.45);
                border-radius: 50%;
                animation: rustle-pika-pulse 2.2s infinite;
           "></div>`
        : '';

    return L.divIcon({
        className: 'rustle-pika-location-pin',
        html: `
            <div style="
                width: 44px;
                height: 48px;
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                position: relative;
            ">
                ${pulseRing}
                <div style="
                    position: relative;
                    z-index: 2;
                    width: 38px;
                    height: 38px;
                    border-radius: 50%;
                    background: #F4DE9B;
                    border: 2.5px solid #162A20;
                    box-shadow: 2px 2px 0px #162A20;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    overflow: hidden;
                    padding: 2px;
                ">
                    <img
                        src="/mascot/pika-face-friendly.png"
                        alt="Your Location"
                        style="width: 100%; height: 100%; object-fit: contain;"
                    />
                </div>
                <div style="
                    position: relative;
                    z-index: 1;
                    width: 10px;
                    height: 10px;
                    background: #C84B31;
                    border-right: 2px solid #162A20;
                    border-bottom: 2px solid #162A20;
                    transform: rotate(45deg);
                    margin-top: -6px;
                "></div>
                <style>
                    @keyframes rustle-pika-pulse {
                        0% { transform: scale(0.85); opacity: 0.9; }
                        50% { transform: scale(1.22); opacity: 0.35; }
                        100% { transform: scale(0.85); opacity: 0.9; }
                    }
                </style>
            </div>
        `,
        iconSize: [44, 48],
        iconAnchor: [22, 44],
        popupAnchor: [0, -40],
    });
}
