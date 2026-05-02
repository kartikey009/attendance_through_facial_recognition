import React, { useEffect, useState } from 'react';
import axios from 'axios';
import { RefreshCw } from 'lucide-react';

const Attendance = () => {
    const [list, setList] = useState([]);
    const [loading, setLoading] = useState(false);

    const fetchAttendance = async () => {
        setLoading(true);
        try {
            const res = await axios.get('http://localhost:8001/attendance');
            setList(res.data.marked || []);
        } catch (err) {
            console.error(err);
        } finally {
            setLoading(false);
        }
    };

    useEffect(() => {
        fetchAttendance();
    }, []);

    return (
        <div className="max-w-4xl mx-auto">
            <div className="flex justify-between items-center mb-6">
                <h2 className="text-3xl font-bold">Attendance Records</h2>
                <button onClick={fetchAttendance} className="btn btn-primary flex items-center gap-2">
                    <RefreshCw size={18} className={loading ? "animate-spin" : ""} /> Refresh
                </button>
            </div>

            <div className="card overflow-hidden p-0">
                <table className="w-full text-left">
                    <thead className="bg-gray-800 text-gray-400 uppercase text-sm">
                        <tr>
                            <th className="px-6 py-4">Name</th>
                            <th className="px-6 py-4">Status</th>
                            <th className="px-6 py-4">Date</th>
                        </tr>
                    </thead>
                    <tbody className="divide-y divide-gray-700">
                        {list.length === 0 ? (
                            <tr>
                                <td colSpan="3" className="px-6 py-8 text-center text-gray-500">
                                    No attendance marked for today.
                                </td>
                            </tr>
                        ) : (
                            list.map((name, i) => (
                                <tr key={i} className="hover:bg-gray-800/50 transition-colors">
                                    <td className="px-6 py-4 font-medium">{name}</td>
                                    <td className="px-6 py-4 text-green-400">Present</td>
                                    <td className="px-6 py-4 text-gray-400">{new Date().toLocaleDateString()}</td>
                                </tr>
                            ))
                        )}
                    </tbody>
                </table>
            </div>
        </div>
    );
};

export default Attendance;
