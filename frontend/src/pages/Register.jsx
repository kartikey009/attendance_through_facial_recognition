import React, { useState } from 'react';
import { useNavigate, Link } from 'react-router-dom';
import { useAuth } from '../context/AuthContext';
import { User, Lock, Calendar, BookOpen, Hash, School, ArrowRight, ChevronDown } from 'lucide-react';
import { motion } from 'framer-motion';

const Register = () => {
    const navigate = useNavigate();
    const { register } = useAuth();
    const [formData, setFormData] = useState({
        name: '',
        dob: '',
        year_joining: '',
        branch: 'B.Tech',
        dept: 'CSE',
        roll_no: '',
        password: '',
        current_year: '1st Year'
    });
    const [error, setError] = useState('');
    const [isLoading, setIsLoading] = useState(false);

    const handleChange = (e) => {
        setFormData({ ...formData, [e.target.name]: e.target.value });
    };

    const handleBranchChange = (e) => {
        const val = e.target.value;
        let dept = '';
        if (val === 'B.Tech') dept = 'CSE';
        setFormData({ ...formData, branch: val, dept });
    };

    const handleSubmit = async (e) => {
        e.preventDefault();
        setIsLoading(true);
        try {
            await register(formData);
            navigate('/');
        } catch (err) {
            setError(err.response?.data?.detail || 'Registration failed');
            setIsLoading(false);
        }
    };

    const InputGroup = ({ icon: Icon, label, ...props }) => (
        <div className="space-y-1.5">
            <label className="text-xs font-medium text-slate-400 ml-1 uppercase tracking-wider">{label}</label>
            <div className="relative group">
                <Icon className="absolute left-4 top-3.5 text-slate-500 group-focus-within:text-blue-400 transition-colors" size={18} />
                <input
                    {...props}
                    className="w-full bg-slate-900/50 border border-slate-800 rounded-xl py-3 pl-12 pr-4 text-slate-200 placeholder-slate-600 focus:outline-none focus:border-blue-500/50 focus:ring-4 focus:ring-blue-500/10 transition-all"
                />
            </div>
        </div>
    );

    const SelectGroup = ({ icon: Icon, label, options, ...props }) => (
        <div className="space-y-1.5">
            <label className="text-xs font-medium text-slate-400 ml-1 uppercase tracking-wider">{label}</label>
            <div className="relative group">
                <Icon className="absolute left-4 top-3.5 text-slate-500 group-focus-within:text-blue-400 transition-colors" size={18} />
                <select
                    {...props}
                    className="w-full bg-slate-900/50 border border-slate-800 rounded-xl py-3 pl-12 pr-10 text-slate-200 appearance-none focus:outline-none focus:border-blue-500/50 focus:ring-4 focus:ring-blue-500/10 transition-all"
                >
                    {options.map(opt => (
                        <option key={opt.value} value={opt.value}>{opt.label}</option>
                    ))}
                </select>
                <ChevronDown className="absolute right-4 top-3.5 text-slate-500 pointer-events-none" size={16} />
            </div>
        </div>
    );

    return (
        <div className="min-h-screen flex bg-slate-950">
            {/* Left Side - Visual */}
            <div className="hidden lg:flex lg:w-1/3 relative overflow-hidden bg-slate-900 items-center justify-center border-r border-slate-800/50">
                <div className="absolute inset-0 bg-[url('/grid.svg')] opacity-[0.05]"></div>
                <div className="absolute inset-0 bg-gradient-to-b from-blue-900/20 to-slate-900"></div>

                <motion.div
                    initial={{ opacity: 0, scale: 0.9 }}
                    animate={{ opacity: 1, scale: 1 }}
                    transition={{ duration: 0.8 }}
                    className="relative z-10 text-center px-8"
                >
                    <h2 className="text-3xl font-bold text-white mb-4">Join the Future</h2>
                    <p className="text-slate-400 leading-relaxed">
                        Create your account to access the automated attendance system.
                    </p>
                </motion.div>
            </div>

            {/* Right Side - Form */}
            <div className="w-full lg:w-2/3 flex items-center justify-center p-6 lg:p-12 overflow-y-auto relative">
                <Link to="/" className="absolute top-6 left-6 group z-20">
                    <span className="font-bold text-white text-lg opacity-80 group-hover:opacity-100 transition-opacity">
                        Automated <span className="text-blue-500">Attendance</span>
                    </span>
                </Link>

                <motion.div
                    initial={{ opacity: 0, y: 20 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.5 }}
                    className="w-full max-w-2xl"
                >
                    <div className="mb-8">
                        <h2 className="text-3xl font-bold text-white mb-2">Create Account</h2>
                        <p className="text-slate-400">Fill in your details to get started.</p>
                    </div>

                    {error && (
                        <motion.div
                            initial={{ opacity: 0, height: 0 }}
                            animate={{ opacity: 1, height: 'auto' }}
                            className="bg-red-500/10 border border-red-500/20 text-red-400 p-4 rounded-xl mb-6 text-sm flex items-center gap-2"
                        >
                            <span className="w-1.5 h-1.5 rounded-full bg-red-500"></span>
                            {error}
                        </motion.div>
                    )}

                    <form onSubmit={handleSubmit} className="grid grid-cols-1 md:grid-cols-2 gap-6">
                        <div className="md:col-span-2">
                            <InputGroup
                                icon={User}
                                label="Full Name"
                                name="name"
                                value={formData.name}
                                onChange={handleChange}
                                placeholder="John Doe"
                                required
                            />
                        </div>

                        <InputGroup
                            icon={Calendar}
                            label="Date of Birth"
                            name="dob"
                            type="date"
                            value={formData.dob}
                            onChange={handleChange}
                            required
                        />

                        <InputGroup
                            icon={Calendar}
                            label="Year of Joining"
                            name="year_joining"
                            type="number"
                            min="2000"
                            max="2030"
                            value={formData.year_joining}
                            onChange={handleChange}
                            placeholder="2024"
                            required
                        />

                        <SelectGroup
                            icon={School}
                            label="Branch"
                            name="branch"
                            value={formData.branch}
                            onChange={handleBranchChange}
                            options={[
                                { value: 'B.Tech', label: 'B.Tech' },
                                { value: 'BCA', label: 'BCA' },
                                { value: 'MCA', label: 'MCA' }
                            ]}
                        />

                        {formData.branch === 'B.Tech' ? (
                            <SelectGroup
                                icon={BookOpen}
                                label="Department"
                                name="dept"
                                value={formData.dept}
                                onChange={handleChange}
                                options={[
                                    { value: 'CSE', label: 'CSE' },
                                    { value: 'ECE', label: 'ECE' }
                                ]}
                            />
                        ) : (
                            <div className="hidden md:block"></div> // Spacer
                        )}

                        <SelectGroup
                            icon={Calendar}
                            label="Current Year"
                            name="current_year"
                            value={formData.current_year}
                            onChange={handleChange}
                            options={[
                                { value: '1st Year', label: '1st Year' },
                                { value: '2nd Year', label: '2nd Year' },
                                { value: '3rd Year', label: '3rd Year' },
                                { value: '4th Year', label: '4th Year' }
                            ]}
                        />

                        <InputGroup
                            icon={Hash}
                            label="Roll Number"
                            name="roll_no"
                            value={formData.roll_no}
                            onChange={handleChange}
                            placeholder="e.g. 2024001"
                            required
                        />

                        <div className="md:col-span-2">
                            <InputGroup
                                icon={Lock}
                                label="Password"
                                name="password"
                                type="password"
                                value={formData.password}
                                onChange={handleChange}
                                placeholder="••••••••"
                                required
                            />
                        </div>

                        <div className="md:col-span-2 pt-4">
                            <button
                                type="submit"
                                disabled={isLoading}
                                className="w-full bg-gradient-to-r from-blue-600 to-indigo-600 hover:from-blue-500 hover:to-indigo-500 text-white font-medium py-3.5 rounded-xl shadow-lg shadow-blue-500/25 active:scale-[0.98] transition-all flex items-center justify-center gap-2 disabled:opacity-70 disabled:cursor-not-allowed"
                            >
                                {isLoading ? (
                                    <div className="w-5 h-5 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                                ) : (
                                    <>Create Account <ArrowRight size={18} /></>
                                )}
                            </button>
                        </div>
                    </form>

                    <p className="mt-8 text-center text-slate-500">
                        Already have an account?{' '}
                        <Link to="/login" className="text-blue-400 hover:text-blue-300 font-medium hover:underline decoration-blue-400/30 underline-offset-4 transition-all">
                            Sign In
                        </Link>
                    </p>
                </motion.div>
            </div>
        </div>
    );
};

export default Register;
