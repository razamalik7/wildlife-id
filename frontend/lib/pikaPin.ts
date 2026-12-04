import L from 'leaflet';

/**
 * Shared Field Press Pika location pin icon used wherever the user's own
 * position or selected sighting coordinate is plotted on Leaflet maps.
 */
export function createPikaLocationIcon(_pulse = false): L.DivIcon {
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
            </div>
        `,
        iconSize: [44, 48],
        iconAnchor: [22, 44],
        popupAnchor: [0, -40],
    });
}
