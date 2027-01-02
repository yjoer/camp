import { get_server_config } from '@flint-js/rspack-plugins/server_config';

const mode = process.env.NODE_ENV === 'production' ? 'production' : 'development';

const config = get_server_config({
	entry: ['./server.ts'],
	mode,
	config_path: import.meta.filename,
});

export default config;
