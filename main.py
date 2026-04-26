import tkinter as tk
from tkinter import ttk
import numpy as np
from collections import deque
import threading
import time
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioMeterInformation
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

class AudioMonitorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Audio Level Monitor")
        self.root.geometry("800x400")
        
        # Audio data storage (10 seconds at ~20 updates/sec = 200 points)
        self.max_points = 200
        self.audio_data = deque([0] * self.max_points, maxlen=self.max_points)
        self.time_data = deque(range(-self.max_points, 0), maxlen=self.max_points)
        
        # Threshold tracking
        self.threshold = -40.0  # Default threshold in dB
        self.below_threshold_count = 0
        self.above_threshold_count = 0
        self.line_color = 'blue'  # Default color
        
        # Monitoring state
        self.monitoring = False
        self.monitor_thread = None
        self.current_session = None
        self.always_on_top = False
        
        # Get audio sessions
        self.sessions = self.get_audio_sessions()
        
        # Setup GUI
        self.setup_gui()
        
        # Start monitoring
        self.start_monitoring()
        
    def get_audio_sessions(self):
        """Get all active audio sessions"""
        sessions = []
        
        # Get all audio sessions
        audio_sessions = AudioUtilities.GetAllSessions()
        
        for session in audio_sessions:
            try:
                if session.Process and session.Process.name():
                    process_name = session.Process.name()
                    sessions.append({
                        'name': process_name,
                        'session': session
                    })
            except Exception as e:
                # Skip sessions from terminated processes
                continue
        
        return sessions
    
    def setup_gui(self):
        """Setup the GUI elements"""
        # Top frame for controls
        control_frame = ttk.Frame(self.root, padding="10")
        control_frame.pack(fill=tk.X)
        
        # Dropdown label
        ttk.Label(control_frame, text="Select Audio Source:").pack(side=tk.LEFT, padx=5)
        
        # Dropdown menu
        self.session_var = tk.StringVar()
        session_names = [s['name'] for s in self.sessions]
        
        if not session_names:
            session_names = ["No audio sources found"]
        
        self.session_dropdown = ttk.Combobox(
            control_frame, 
            textvariable=self.session_var,
            values=session_names,
            state='readonly',
            width=40
        )
        self.session_dropdown.pack(side=tk.LEFT, padx=5)
        
        if session_names and session_names[0] != "No audio sources found":
            self.session_dropdown.current(0)
            self.session_var.set(session_names[0])
        
        # Refresh button
        ttk.Button(control_frame, text="Refresh Sources", command=self.refresh_sources).pack(side=tk.LEFT, padx=5)
        
        # Pin button
        self.pin_button = ttk.Button(control_frame, text="📌 Pin", command=self.toggle_always_on_top)
        self.pin_button.pack(side=tk.LEFT, padx=5)
        
        # Threshold input
        ttk.Label(control_frame, text="Threshold (dB):").pack(side=tk.LEFT, padx=(20, 5))
        self.threshold_var = tk.StringVar(value="-40.0")
        self.threshold_entry = ttk.Entry(control_frame, textvariable=self.threshold_var, width=10)
        self.threshold_entry.pack(side=tk.LEFT, padx=5)
        self.threshold_entry.bind('<Return>', self.update_threshold)
        ttk.Button(control_frame, text="Set", command=self.update_threshold).pack(side=tk.LEFT, padx=5)
        
        # Current level display
        self.level_label = ttk.Label(control_frame, text="Level: 0.00 dB", font=('Arial', 10, 'bold'))
        self.level_label.pack(side=tk.RIGHT, padx=5)
        
        # Matplotlib figure for timeline
        self.fig = Figure(figsize=(8, 3), dpi=100, facecolor='#f0f0f0')
        self.ax = self.fig.add_subplot(111)
        self.ax.set_xlim(-self.max_points, 0)
        self.ax.set_ylim(-60, 0)
        self.ax.set_xlabel('Time (samples, ~0.05s each)')
        self.ax.set_ylabel('Level (dB)')
        self.ax.set_title('Audio Level Timeline (Last 10 Seconds)')
        self.ax.grid(True, alpha=0.3)
        self.ax.set_facecolor('#ffffff')
        
        # Initial line
        self.line, = self.ax.plot(list(self.time_data), list(self.audio_data), 'b-', linewidth=1.5)
        
        # Threshold line
        self.threshold_line = self.ax.axhline(y=self.threshold, color='red', linestyle='--', linewidth=1, alpha=0.7, label='Threshold')
        
        # Embed plot in tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
    def refresh_sources(self):
        """Refresh the list of audio sources"""
        self.sessions = self.get_audio_sessions()
        session_names = [s['name'] for s in self.sessions]
        
        if not session_names:
            session_names = ["No audio sources found"]
        
        self.session_dropdown['values'] = session_names
        
        if session_names and session_names[0] != "No audio sources found":
            self.session_dropdown.current(0)
            self.session_var.set(session_names[0])
    
    def toggle_always_on_top(self):
        """Toggle always on top window mode"""
        self.always_on_top = not self.always_on_top
        self.root.attributes('-topmost', self.always_on_top)
        
        # Update button text
        if self.always_on_top:
            self.pin_button.config(text="📌 Unpin")
        else:
            self.pin_button.config(text="📌 Pin")
    
    def update_threshold(self, event=None):
        """Update the threshold value"""
        try:
            new_threshold = float(self.threshold_var.get())
            if -60 <= new_threshold <= 0:
                self.threshold = new_threshold
                self.threshold_line.set_ydata([self.threshold, self.threshold])
                self.canvas.draw_idle()
            else:
                # Reset to previous valid value
                self.threshold_var.set(str(self.threshold))
        except ValueError:
            # Reset to previous valid value
            self.threshold_var.set(str(self.threshold))
    
    def get_audio_level(self):
        """Get audio level from selected session"""
        selected_name = self.session_var.get()
        
        if not selected_name or selected_name == "No audio sources found":
            return -60  # Silence
        
        # Find the session
        for session_info in self.sessions:
            if session_info['name'] == selected_name:
                try:
                    # Get the audio meter interface
                    meter = session_info['session']._ctl.QueryInterface(IAudioMeterInformation)
                    peak = meter.GetPeakValue()
                    
                    # Convert to dB
                    if peak > 0:
                        db = 20 * np.log10(peak)
                    else:
                        db = -60  # Silence threshold
                    
                    return max(db, -60)  # Clamp at -60 dB
                except Exception as e:
                    # Session might have ended or error occurred
                    return -60
        
        return -60
    
    def monitor_audio(self):
        """Monitor audio levels in background thread"""
        while self.monitoring:
            level = self.get_audio_level()
            
            # Update data
            self.audio_data.append(level)
            
            # Track threshold crossings
            if level < self.threshold:
                self.below_threshold_count += 1
                self.above_threshold_count = 0
            else:
                self.above_threshold_count += 1
                self.below_threshold_count = 0
            
            # Determine color based on threshold duration
            # 1 second at 20 updates/sec = 20 counts
            # 0.3 seconds at 20 updates/sec = 6 counts
            if self.below_threshold_count >= 40:
                new_color = 'green'
            elif self.above_threshold_count >= 6:
                new_color = 'blue'
            else:
                new_color = self.line_color  # Keep current color
            
            # Update GUI in main thread
            self.root.after(0, self.update_gui, level, new_color)
            
            time.sleep(0.05)  # Update ~20 times per second
    
    def update_gui(self, level, color):
        """Update GUI elements with new audio level"""
        # Update label
        self.level_label.config(text=f"Level: {level:.2f} dB")
        
        # Update line color if changed
        if color != self.line_color:
            self.line_color = color
            self.line.set_color(color)
        
        # Update plot
        self.line.set_ydata(list(self.audio_data))
        
        # Adjust y-axis if needed
        max_val = max(self.audio_data)
        if max_val > -10:
            self.ax.set_ylim(-60, 5)
        else:
            self.ax.set_ylim(-60, 0)
        
        self.canvas.draw_idle()
    
    def start_monitoring(self):
        """Start the monitoring thread"""
        if not self.monitoring:
            self.monitoring = True
            self.monitor_thread = threading.Thread(target=self.monitor_audio, daemon=True)
            self.monitor_thread.start()
    
    def stop_monitoring(self):
        """Stop the monitoring thread"""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=1)

def main():
    root = tk.Tk()
    app = AudioMonitorGUI(root)
    
    # Handle window close
    def on_closing():
        app.stop_monitoring()
        root.destroy()
    
    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()

if __name__ == "__main__":
    main() 