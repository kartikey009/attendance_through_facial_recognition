import React from 'react';
import { NavLink, Link } from 'react-router-dom';
import { useAuth } from '../context/AuthContext';
import { LayoutDashboard, Database, BrainCircuit, ScanFace, ClipboardList, LogOut } from 'lucide-react';

import clsx from 'clsx';

const NavItem = ({ to, icon: Icon, label }) => (
    <NavLink
        to={to}
        className={({ isActive }) =>
            clsx(
                "flex items-center gap-3 px-4 py-3 rounded-lg transition-all duration-200 group",
                isActive
                    ? "bg-blue-600/20 text-blue-400 border border-blue-500/20"
                    : "text-slate-400 hover:bg-slate-800/50 hover:text-slate-200"
            )
        }
    >
        <Icon size={20} className={clsx("transition-colors", ({ isActive }) => isActive ? "text-blue-400" : "group-hover:text-white")} />
        <span className="font-medium">{label}</span>
    </NavLink>
);

const Sidebar = () => {
    const { logout } = useAuth();

    return (
        <div className="w-72 bg-slate-900/80 backdrop-blur-xl border-r border-slate-800 flex flex-col p-6">
            <div className="mb-10 px-2">
                <Link to="/" className="block group">
                    <h1 className="text-lg font-bold text-white tracking-tight leading-tight group-hover:text-blue-400 transition-colors">
                        Automated <br />
                        <span className="text-blue-500">Attendance System</span>
                    </h1>
                    <p className="text-xs text-slate-500 font-medium mt-2">Face Recognition Powered</p>
                </Link>
            </div>

            <nav className="flex flex-col gap-2">
                <NavItem to="/" icon={LayoutDashboard} label="Dashboard" />
                <NavItem to="/dataset" icon={Database} label="Create Dataset" />
                <NavItem to="/training" icon={BrainCircuit} label="Train Model" />
                <NavItem to="/recognition" icon={ScanFace} label="Recognition" />
                <NavItem to="/attendance" icon={ClipboardList} label="Attendance" />
            </nav>

            <div className="mt-auto pt-6 border-t border-slate-800">
                <button
                    onClick={logout}
                    className="w-full flex items-center gap-3 px-4 py-3 rounded-lg text-slate-400 hover:bg-red-500/10 hover:text-red-400 transition-all duration-200 mb-4 group"
                >
                    <LogOut size={20} className="group-hover:text-red-400 transition-colors" />
                    <span className="font-medium">Sign Out</span>
                </button>

                <div className="px-4 py-3 rounded-xl bg-slate-800/50 border border-slate-700/50">
                    <p className="text-xs text-slate-400 mb-1">System Status</p>
                    <div className="flex items-center gap-2">
                        <div className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse"></div>
                        <span className="text-sm font-medium text-emerald-400">Operational</span>
                    </div>
                </div>
            </div>
        </div>
    );
};

export default Sidebar;
