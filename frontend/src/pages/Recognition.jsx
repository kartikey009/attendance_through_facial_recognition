import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { Play, Square, CheckCircle } from 'lucide-react';

const Recognition = () => {
    const [active, setActive] = useState(false);
    const [marked, setMarked] = useState([]);

    const startRecognition = async () => {
        try {
            await axios.post('http://localhost:8001/recognition/start');
            setActive(true);
        } catch (err) {
            console.error(err);
        }
    };

    const stopRecognition = async () => {
        try {
            await axios.post('http://localhost:8001/stop');
            setActive(false);
        } catch (err) {
            console.error(err);
        }
    };

    const markAttendance = async () => {
        try {
            const res = await axios.post('http://localhost:8001/mark');
            if (res.data.names && res.data.names.length > 0) {
                setMarked(prev => [...new Set([...prev, ...res.data.names])]);
            }
        } catch (err) {
            console.error(err);
        }
    };

    // Stop on unmount
    useEffect(() => {
        return () => {
            if (active) stopRecognition();
        };
    }, []);

    return (
        <div className="max-w-6xl mx-auto h-[calc(100vh-100px)] flex flex-col">
            <div className="flex justify-between items-center mb-6">
                <h2 className="text-3xl font-bold">Face Recognition</h2>
                <div className="flex gap-4">
                    {!active ? (
                        <button onClick={startRecognition} className="btn btn-primary flex items-center gap-2">
                            <Play size={18} /> Start Camera
                        </button>
                    ) : (
                        <>
                            <button onClick={markAttendance} className="btn btn-success flex items-center gap-2">
                                <CheckCircle size={18} /> Mark Present
                            </button>
                            <button onClick={stopRecognition} className="btn btn-danger flex items-center gap-2">
                                <Square size={18} /> Stop
                            </button>
                        </>
                    )}
                </div>
            </div>

            <div className="flex-1 grid grid-cols-1 lg:grid-cols-3 gap-6 min-h-0">
                <div className="lg:col-span-2 bg-black rounded-lg border-2 border-gray-800 overflow-hidden relative flex items-center justify-center">
                    {active ? (
                        <img
                            src="http://localhost:8001/video_feed"
                            alt="Recognition Feed"
                            className="w-full h-full object-contain"
                        />
                    ) : (
                        <div className="text-gray-500">Camera Offline</div>
                    )}
                </div>

                <div className="card flex flex-col min-h-0">
                    <h3 className="text-xl font-semibold mb-4 border-b border-gray-700 pb-2">Marked Today</h3>
                    <div className="flex-1 overflow-auto">
                        {marked.length === 0 ? (
                            <p className="text-gray-500 italic">No one marked yet in this session.</p>
                        ) : (
                            <ul className="space-y-2">
                                {marked.map((name, i) => (
                                    <li key={i} className="flex items-center gap-2 text-green-400">
                                        <CheckCircle size={16} />
                                        <span>{name}</span>
                                    </li>
                                ))}
                            </ul>
                        )}
                    </div>
                </div>
            </div>
        </div>
    );
};

export default Recognition;
