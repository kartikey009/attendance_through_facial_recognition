import React, { createContext, useState, useContext, useEffect } from 'react';
import axios from 'axios';

const AuthContext = createContext(null);

export const AuthProvider = ({ children }) => {
    const [user, setUser] = useState(null);
    const [loading, setLoading] = useState(true);

    useEffect(() => {
        const token = localStorage.getItem('token');
        if (token) {
            axios.defaults.headers.common['Authorization'] = `Bearer ${token}`;
            fetchUser();
        } else {
            setLoading(false);
        }
    }, []);

    const fetchUser = async () => {
        try {
            const res = await axios.get('http://localhost:8001/auth/me');
            setUser(res.data);
            return res.data;
        } catch (err) {
            console.error("fetchUser failed:", err);
            localStorage.removeItem('token');
            delete axios.defaults.headers.common['Authorization'];
            return null;
        } finally {
            setLoading(false);
        }
    };

    const login = async (roll_no, password) => {
        setLoading(true);
        console.log('Login called for:', roll_no);
        try {
            const res = await axios.post('http://localhost:8001/auth/login', { roll_no, password });
            console.log('Login response:', res.data);
            const { access_token, user_name } = res.data;
            localStorage.setItem('token', access_token);
            axios.defaults.headers.common['Authorization'] = `Bearer ${access_token}`;
            console.log('Fetching user...');
            const userData = await fetchUser();
            console.log('User fetched:', userData);
            if (!userData) throw new Error("Failed to fetch user profile");
            return true;
        } catch (error) {
            console.error('Login error:', error);
            throw error;
        }
    };

    const register = async (userData) => {
        const res = await axios.post('http://localhost:8001/auth/register', userData);
        const { access_token } = res.data;
        localStorage.setItem('token', access_token);
        axios.defaults.headers.common['Authorization'] = `Bearer ${access_token}`;
        await fetchUser();
        return true;
    };

    const logout = () => {
        localStorage.removeItem('token');
        delete axios.defaults.headers.common['Authorization'];
        setUser(null);
    };

    return (
        <AuthContext.Provider value={{ user, login, register, logout, loading }}>
            {!loading && children}
        </AuthContext.Provider>
    );
};

export const useAuth = () => useContext(AuthContext);
