import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { Activity, Users, Database, BrainCircuit, ArrowRight } from 'lucide-react';
import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';

const Dashboard = () => {
    const [status, setStatus] = useState('Checking...');
    const [stats, setStats] = useState({
        users: 0,
        attendanceToday: 0,
        models: 1
    });

    useEffect(() => {
        axios.get('http://localhost:8001/')
            .then(() => setStatus('Online'))
            .catch(() => setStatus('Offline'));

        // Mock stats fetch - in real app, fetch from backend
        // setStats(...)
    }, []);

    const container = {
        hidden: { opacity: 0 },
        show: {
            opacity: 1,
            transition: {
                staggerChildren: 0.1
            }
        }
    };

    const item = {
        hidden: { opacity: 0, y: 20 },
        show: { opacity: 1, y: 0 }
    };

    const StatCard = ({ icon: Icon, label, value, color, delay }) => (
        <motion.div
            variants={item}
            className="card group hover:border-blue-500/30 transition-all duration-300"
        >
            <div className="flex items-start justify-between mb-4">
                <div className={`p-3 rounded-xl bg-${color}-500/10 text-${color}-400 group-hover:bg-${color}-500/20 transition-colors`}>
                    <Icon size={24} />
                </div>
                {label === 'System Status' && (
                    <span className={`px-2 py-1 rounded text-xs font-medium ${value === 'Online' ? 'bg-emerald-500/10 text-emerald-400' : 'bg-red-500/10 text-red-400'
                        }`}>
                        {value}
                    </span>
                )}
            </div>
            <h3 className="text-slate-400 text-sm font-medium mb-1">{label}</h3>
            <p className="text-2xl font-bold text-white">{value}</p>
        </motion.div>
    );

    const QuickAction = ({ to, icon: Icon, title, desc, color }) => (
        <Link to={to} className="block group">
            <motion.div
                whileHover={{ scale: 1.02 }}
                whileTap={{ scale: 0.98 }}
                className="h-full p-6 rounded-2xl bg-slate-900/50 border border-slate-800 hover:border-blue-500/30 hover:bg-slate-800/50 transition-all duration-300 relative overflow-hidden"
            >
                <div className={`absolute top-0 right-0 p-3 opacity-10 group-hover:opacity-20 transition-opacity text-${color}-500`}>
                    <Icon size={100} />
                </div>
                <div className={`w-12 h-12 rounded-xl bg-${color}-500/10 text-${color}-400 flex items-center justify-center mb-4 group-hover:scale-110 transition-transform duration-300`}>
                    <Icon size={24} />
                </div>
                <h3 className="text-lg font-bold text-white mb-2 group-hover:text-blue-400 transition-colors">{title}</h3>
                <p className="text-slate-400 text-sm mb-4">{desc}</p>
                <div className="flex items-center text-blue-400 text-sm font-medium opacity-0 group-hover:opacity-100 transform translate-x-[-10px] group-hover:translate-x-0 transition-all duration-300">
                    Get Started <ArrowRight size={16} className="ml-1" />
                </div>
            </motion.div>
        </Link>
    );

    return (
        <div className="max-w-7xl mx-auto">
            <div className="mb-8">
                <h1 className="text-3xl font-bold text-white mb-2">Dashboard</h1>
                <p className="text-slate-400">Overview of your attendance system.</p>
            </div>

            <motion.div
                variants={container}
                initial="hidden"
                animate="show"
                className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6 mb-10"
            >
                <StatCard icon={Activity} label="System Status" value={status} color="emerald" />
                <StatCard icon={Users} label="Total Students" value="--" color="blue" />
                <StatCard icon={Database} label="Dataset Images" value="--" color="purple" />
                <StatCard icon={BrainCircuit} label="Model Version" value="v1.0" color="amber" />
            </motion.div>

            <h2 className="text-xl font-bold text-white mb-6">Quick Actions</h2>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                <QuickAction
                    to="/dataset"
                    icon={Users}
                    title="Create Dataset"
                    desc="Register new students and capture face data."
                    color="blue"
                />
                <QuickAction
                    to="/training"
                    icon={BrainCircuit}
                    title="Train Model"
                    desc="Update the recognition model with new data."
                    color="purple"
                />
                <QuickAction
                    to="/recognition"
                    icon={Activity}
                    title="Start Recognition"
                    desc="Launch the camera for real-time attendance."
                    color="emerald"
                />
            </div>
        </div>
    );
};

export default Dashboard;
