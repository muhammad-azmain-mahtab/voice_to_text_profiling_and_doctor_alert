import smtplib
import colorama
import threading
import time
from colorama import Fore, Style
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from queue import Queue
from datetime import datetime
from config import (
    DOCTOR_EMAIL, SENDER_EMAIL, SENDER_PASSWORD, SMTP_SERVER, SMTP_PORT, 
    SEND_EMAIL, SMTP_TIMEOUT, EMAIL_RETRY_ENABLED, EMAIL_MAX_RETRIES, 
    EMAIL_RETRY_DELAY, USE_ASYNC_ALERTS
)

class Alerter:
    def __init__(self):
        self.sender_email = SENDER_EMAIL
        self.sender_password = SENDER_PASSWORD
        self.smtp_server = SMTP_SERVER
        self.smtp_port = SMTP_PORT
        self.doctor_email = DOCTOR_EMAIL
        self.send_email_enabled = SEND_EMAIL
        self.smtp_timeout = SMTP_TIMEOUT
        self.retry_enabled = EMAIL_RETRY_ENABLED
        self.max_retries = EMAIL_MAX_RETRIES
        self.retry_delay = EMAIL_RETRY_DELAY
        self.use_async = USE_ASYNC_ALERTS
        
        # Async alert queue
        if self.use_async:
            self.alert_queue = Queue()
            self.alert_worker_thread = threading.Thread(
                target=self._alert_worker,
                daemon=True,
                name="AlertWorker"
            )
            self.alert_worker_thread.start()
            print(f"{Fore.CYAN}[ALERTER] Async alert queue initialized{Style.RESET_ALL}")
    
    def _alert_worker(self):
        """Background worker thread for sending alerts asynchronously"""
        while True:
            try:
                alert_data = self.alert_queue.get()
                if alert_data is None:  # Poison pill to stop worker
                    break
                
                risk = alert_data['risk']
                transcript = alert_data['transcript']
                filename = alert_data.get('filename', 'Unknown')
                
                # Send the alert with retry logic
                success = self._send_alert_with_retry(risk, transcript, filename)
                
                if not success:
                    print(f"{Fore.RED}[ALERTER] Failed to send alert after all retries: {filename}{Style.RESET_ALL}")
                
            except Exception as e:
                print(f"{Fore.RED}[ALERTER] Error in alert worker: {e}{Style.RESET_ALL}")
            finally:
                self.alert_queue.task_done()
    
    def alert(self, risk, transcript, filename=None):
        """Send email alert based on risk level (async or sync based on config)"""
        if self.use_async:
            # Queue the alert for async processing
            self.alert_queue.put({
                'risk': risk,
                'transcript': transcript,
                'filename': filename
            })
            print(f"{Fore.CYAN}[ALERTER] Alert queued for async processing: {risk}{Style.RESET_ALL}")
            return True  # Return immediately
        else:
            # Synchronous processing
            return self._send_alert_with_retry(risk, transcript, filename)
    
    def _send_alert_with_retry(self, risk, transcript, filename):
        """Send alert with retry logic"""
        success = False
        
        if risk == "HIGH":
            subject = "🚨 URGENT: High-Risk Patient Alert"
            body = f"""
            URGENT PATIENT ALERT
            
            Risk Level: HIGH
            Transcript: {transcript}
            File: {filename or 'Unknown'}
            Timestamp: {self._get_timestamp()}
            
            Action Required: Immediate medical attention needed.
            
            This is an automated alert from the Patient Monitoring System.
            """
            color = Fore.RED
            emoji = "🚨"
            
        elif risk == "MEDIUM":
            subject = "⚠️ Patient Alert: Medium Risk"
            body = f"""
            PATIENT ALERT
            
            Risk Level: MEDIUM
            Transcript: {transcript}
            File: {filename or 'Unknown'}
            Timestamp: {self._get_timestamp()}
            
            Action Required: Review when available.
            
            This is an automated alert from the Patient Monitoring System.
            """
            color = Fore.YELLOW
            emoji = "⚠️"
        else:
            # No alert needed for LOW risk
            return True
        
        if self.send_email_enabled:
            # Try sending with retries
            for attempt in range(self.max_retries if self.retry_enabled else 1):
                success = self._send_email(subject, body)
                
                if success:
                    print(f"{color}{emoji} [ALERT SENT] Email to {self.doctor_email}: {risk} RISK (Attempt {attempt + 1}){Style.RESET_ALL}")
                    break
                else:
                    if self.retry_enabled and attempt < self.max_retries - 1:
                        print(f"{color}{emoji} [ALERT RETRY] Attempt {attempt + 1} failed. Retrying in {self.retry_delay}s...{Style.RESET_ALL}")
                        time.sleep(self.retry_delay)
                    else:
                        print(f"{color}{emoji} [ALERT FAILED] Could not send email after {attempt + 1} attempt(s).{Style.RESET_ALL}")
        else:
            success = True
            print(f"{color}{emoji} [ALERT LOGGED] {risk} RISK: {transcript} (Email disabled in config){Style.RESET_ALL}")
        
        return success
    
    def _send_email(self, subject, body):
        """Send email via SMTP"""
        try:
            # Create message
            msg = MIMEMultipart()
            msg['From'] = self.sender_email
            msg['To'] = self.doctor_email
            msg['Subject'] = subject
            msg.attach(MIMEText(body, 'plain'))
            
            # Connect to SMTP server and send
            with smtplib.SMTP(self.smtp_server, self.smtp_port, timeout=self.smtp_timeout) as server:
                server.starttls()  # Enable TLS encryption
                server.login(self.sender_email, self.sender_password)
                server.send_message(msg)
            
            return True
            
        except smtplib.SMTPAuthenticationError:
            print(f"{Fore.RED}[Email Error] Authentication failed. Check email/password.{Style.RESET_ALL}")
            return False
        except smtplib.SMTPException as e:
            print(f"{Fore.RED}[Email Error] SMTP error: {e}{Style.RESET_ALL}")
            return False
        except Exception as e:
            print(f"{Fore.RED}[Email Error] Unexpected error: {e}{Style.RESET_ALL}")
            return False
    
    def _get_timestamp(self):
        """Get current timestamp as string"""
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    def shutdown(self):
        """Gracefully shutdown the alert worker"""
        if self.use_async:
            self.alert_queue.put(None)  # Poison pill
            self.alert_worker_thread.join(timeout=5)
            print(f"{Fore.CYAN}[ALERTER] Shutdown complete{Style.RESET_ALL}")
        from datetime import datetime
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")