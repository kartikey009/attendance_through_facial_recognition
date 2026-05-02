import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { BrainCircuit } from 'lucide-react';

const Training = () => {
  const [loading, setLoading] = useState(false);
  const [status, setStatus] = useState({ progress: 0, message: '', status: 'idle' });

  useEffect(() => {
    let interval;
    if (loading) {
      interval = setInterval(async () => {
        try {
          const res = await axios.get('http://localhost:8001/train/status');
          setStatus(res.data);
          if (res.data.status === 'completed' || res.data.status === 'error') {
            setLoading(false);
          }
        } catch (err) {
          console.error(err);
        }
      }, 1000);
    }
    return () => clearInterval(interval);
  }, [loading]);

  const startTraining = async () => {
    setLoading(true);
    try {
      await axios.post('http://localhost:8001/train');
    } catch (err) {
      console.error(err);
      setLoading(false);
    }
  };

  return (
    <div className="max-w-2xl mx-auto">
      <h2 className="text-3xl font-bold mb-6">Train Model</h2>

      <div className="card text-center py-12">
        <div className="mb-6 flex justify-center">
          <div className="p-4 bg-gray-800 rounded-full">
            <BrainCircuit size={48} className="text-primary" />
          </div>
        </div>

        <h3 className="text-xl font-semibold mb-2">Update Recognition Model</h3>
        <p className="text-gray-400 mb-8 max-w-md mx-auto">
          Process the collected dataset images to update the face recognition classifier.
        </p>

        {!loading && status.status !== 'completed' && (
          <button
            onClick={startTraining}
            className="btn btn-success px-8 py-3 text-lg"
          >
            Start Training
          </button>
        )}

        {loading && (
          <div className="w-full max-w-md mx-auto">
            <div className="flex justify-between text-sm mb-1">
              <span>{status.message}</span>
              <span>{status.progress}%</span>
            </div>
            <div className="w-full bg-gray-700 rounded-full h-2.5">
              <div
                className="bg-primary h-2.5 rounded-full transition-all duration-300"
                style={{ width: `${status.progress}%` }}
              ></div>
            </div>
          </div>
        )}

        {status.status === 'completed' && (
          <div className="mt-6 p-4 bg-green-900/30 text-green-400 rounded border border-green-800">
            <h4 className="font-bold">Training Complete!</h4>
            <p>The model has been successfully updated.</p>
            <button
              onClick={() => setStatus({ ...status, status: 'idle' })}
              className="mt-4 text-sm underline hover:text-green-300"
            >
              Train Again
            </button>
          </div>
        )}

        {status.status === 'error' && (
          <div className="mt-6 p-4 bg-red-900/30 text-red-400 rounded border border-red-800">
            <h4 className="font-bold">Training Failed</h4>
            <p>{status.message}</p>
            <button
              onClick={() => setStatus({ ...status, status: 'idle' })}
              className="mt-4 text-sm underline hover:text-red-300"
            >
              Try Again
            </button>
          </div>
        )}
      </div>
    </div>
  );
};

export default Training;
