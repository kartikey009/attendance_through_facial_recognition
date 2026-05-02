import React, { useRef, useState } from 'react';
import axios from 'axios';
import { Upload } from 'lucide-react';

const Dataset = () => {
    const [name, setName] = useState('');
    const [branch, setBranch] = useState('B.Tech');
    const [dept, setDept] = useState('CSE');
    const [year, setYear] = useState('1st Year');
    const [capturing, setCapturing] = useState(false);
    const [message, setMessage] = useState('');
    const [importing, setImporting] = useState(false);
    const fileInputRef = useRef(null);

    const handleBranchChange = (e) => {
        const val = e.target.value;
        setBranch(val);
        if (val === 'B.Tech') setDept('CSE');
        else setDept('');
    };

    const startCapture = async () => {
        if (!name) return;
        setCapturing(true);
        try {
            await axios.post('http://localhost:8001/dataset/start', {
                username: name,
                branch,
                dept,
                year
            });
            setMessage(`Capture started for ${name}. Look at the camera!`);
        } catch (err) {
            console.error(err);
            setMessage('Error starting capture');
            setCapturing(false);
        }
    };

    const stopCapture = async () => {
        try {
            await axios.post('http://localhost:8001/stop');
            setCapturing(false);
            setMessage('Capture stopped.');
        } catch (err) {
            console.error(err);
        }
    };

    const importImages = async (e) => {
        const files = Array.from(e.target.files || []);
        if (!name || files.length === 0) return;

        const form = new FormData();
        form.append('username', name);
        form.append('branch', branch);
        form.append('dept', dept);
        form.append('year', year);
        files.forEach((file) => form.append('files', file));

        setImporting(true);
        setMessage(`Importing ${files.length} image${files.length === 1 ? '' : 's'}...`);

        try {
            const res = await axios.post('http://localhost:8001/dataset/import', form, {
                headers: { 'Content-Type': 'multipart/form-data' }
            });
            const { imported = 0, skipped = 0, failed = 0 } = res.data || {};
            setMessage(`Imported ${imported} image(s). Skipped ${skipped}, failed ${failed}.`);
        } catch (err) {
            console.error(err);
            setMessage('Error importing images');
        } finally {
            setImporting(false);
            if (fileInputRef.current) fileInputRef.current.value = '';
        }
    };

    return (
        <div className="max-w-4xl mx-auto">
            <h2 className="text-3xl font-bold mb-6">Create Dataset</h2>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
                <div className="card">
                    <h3 className="text-xl font-semibold mb-4">New User Registration</h3>

                    <div className="space-y-4">
                        <div>
                            <label className="block text-sm font-medium text-gray-400 mb-1">Full Name</label>
                            <input
                                type="text"
                                value={name}
                                onChange={(e) => setName(e.target.value)}
                                className="input-field"
                                placeholder="Enter student name"
                            />
                        </div>

                        <div>
                            <label className="block text-sm font-medium text-gray-400 mb-1">Branch</label>
                            <select value={branch} onChange={handleBranchChange} className="input-field appearance-none">
                                <option value="B.Tech">B.Tech</option>
                                <option value="BCA">BCA</option>
                                <option value="MCA">MCA</option>
                            </select>
                        </div>

                        {branch === 'B.Tech' && (
                            <div>
                                <label className="block text-sm font-medium text-gray-400 mb-1">Department</label>
                                <select value={dept} onChange={(e) => setDept(e.target.value)} className="input-field appearance-none">
                                    <option value="CSE">CSE</option>
                                    <option value="ECE">ECE</option>
                                </select>
                            </div>
                        )}

                        <div>
                            <label className="block text-sm font-medium text-gray-400 mb-1">Current Year</label>
                            <select value={year} onChange={(e) => setYear(e.target.value)} className="input-field appearance-none">
                                <option value="1st Year">1st Year</option>
                                <option value="2nd Year">2nd Year</option>
                                <option value="3rd Year">3rd Year</option>
                                <option value="4th Year">4th Year</option>
                            </select>
                        </div>

                        <div className="flex gap-3 mt-6">
                            <button
                                onClick={startCapture}
                                disabled={capturing || !name}
                                className="btn btn-primary flex-1"
                            >
                                {capturing ? 'Capturing...' : 'Start Capture'}
                            </button>

                            {capturing && (
                                <button
                                    onClick={stopCapture}
                                    className="btn btn-danger"
                                >
                                    Stop
                                </button>
                            )}
                        </div>

                        <input
                            ref={fileInputRef}
                            type="file"
                            accept="image/png,image/jpeg,image/jpg,image/bmp,image/webp"
                            multiple
                            onChange={importImages}
                            className="hidden"
                        />

                        <button
                            onClick={() => fileInputRef.current?.click()}
                            disabled={!name || importing}
                            className="btn btn-success w-full flex items-center justify-center gap-2"
                        >
                            <Upload size={18} />
                            {importing ? 'Importing...' : 'Import Images'}
                        </button>

                        {message && (
                            <div className="mt-4 p-3 bg-gray-800 rounded text-sm text-gray-300">
                                {message}
                            </div>
                        )}
                    </div>
                </div>

                <div className="card flex flex-col">
                    <h3 className="text-xl font-semibold mb-4">Camera Preview</h3>
                    <div className="flex-1 bg-black rounded-lg overflow-hidden relative min-h-[300px]">
                        <img
                            src="http://localhost:8001/video_feed"
                            alt="Camera Feed"
                            className="w-full h-full object-cover"
                        />
                        {capturing && (
                            <div className="absolute top-4 right-4 animate-pulse">
                                <div className="w-4 h-4 bg-red-500 rounded-full"></div>
                            </div>
                        )}
                    </div>
                    <p className="text-sm text-gray-500 mt-4 text-center">
                        Ensure good lighting and face the camera directly.
                    </p>
                </div>
            </div>
        </div >
    );
};

export default Dataset;
