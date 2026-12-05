import type { Metadata, Viewport } from 'next';
import Navbar from '@/components/Navbar';
import Footer from '@/components/Footer';
import './globals.css';

export const metadata: Metadata = {
  title: 'CapacityBench — Every millisecond. Every dollar.',
  description: 'Can you buy the cheapest GPU capacity that meets the target? Explore CapacityBench, an evaluation of AI agents on serverless capacity planning.',
};

export const viewport: Viewport = { themeColor: '#0c1110' };

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased">
        <a className="skip" href="#challenge">Skip to the challenge</a>
        <Navbar />
        {children}
        <Footer />
      </body>
    </html>
  );
}
