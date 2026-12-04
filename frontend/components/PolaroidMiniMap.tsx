'use client';

import { MapContainer, TileLayer, Marker } from 'react-leaflet';
import 'leaflet/dist/leaflet.css';
import { createPikaLocationIcon } from '@/lib/pikaPin';

const sightingPikaPin = createPikaLocationIcon(false);

interface PolaroidMiniMapProps {
    lat: number;
    lng: number;
}

export default function PolaroidMiniMap({ lat, lng }: PolaroidMiniMapProps) {
    return (
        <div className="w-full h-32 rounded-xl overflow-hidden border-2 border-[#162A20]">
            <MapContainer
                center={[lat, lng]}
                zoom={10}
                style={{ height: '100%', width: '100%' }}
                zoomControl={false}
                attributionControl={false}
                dragging={false}
                scrollWheelZoom={false}
            >
                <TileLayer url="https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}" />
                <Marker position={[lat, lng]} icon={sightingPikaPin} />
            </MapContainer>
        </div>
    );
}
