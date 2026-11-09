"""Initial schema for Econz RAG PostgreSQL database

Revision ID: 001_initial_schema
Revises: 
Create Date: 2026-09-08 15:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = '001_initial_schema'
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Enable pgcrypto extension if available
    op.execute('CREATE EXTENSION IF NOT EXISTS "pgcrypto";')

    # 1. ingested_documents
    op.create_table(
        'ingested_documents',
        sa.Column('id', sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column('doc_id', sa.Text(), nullable=False, unique=True),
        sa.Column('filename', sa.Text(), nullable=False),
        sa.Column('industry', sa.Text(), nullable=False),
        sa.Column('doc_type', sa.Text(), nullable=False),
        sa.Column('source_path', sa.Text(), nullable=False),
        sa.Column('chunk_count', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('ingested_at', sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index('idx_ingested_doc_type', 'ingested_documents', ['doc_type'])
    op.create_index('idx_ingested_industry', 'ingested_documents', ['industry'])

    # 2. crawled_pages
    op.create_table(
        'crawled_pages',
        sa.Column('id', sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column('domain', sa.Text(), nullable=False),
        sa.Column('source_url', sa.Text(), nullable=False, unique=True),
        sa.Column('page_type', sa.Text(), nullable=False),
        sa.Column('raw_text', sa.Text(), nullable=True),
        sa.Column('extracted', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column('scraped_at', sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column('status', sa.Text(), nullable=False),
    )
    op.create_index('idx_crawled_domain', 'crawled_pages', ['domain'])
    op.create_index('idx_crawled_status', 'crawled_pages', ['status'])

    # 3. conversations
    op.create_table(
        'conversations',
        sa.Column('session_id', sa.Text(), primary_key=True),
        sa.Column('title', sa.Text(), nullable=False, server_default='New Pitch Brief'),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column('updated_at', sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index('idx_conversations_updated', 'conversations', [sa.text('updated_at DESC')])

    # 4. messages
    op.create_table(
        'messages',
        sa.Column('id', sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column('session_id', sa.Text(), sa.ForeignKey('conversations.session_id', ondelete='CASCADE'), nullable=False),
        sa.Column('turn_index', sa.Integer(), nullable=False),
        sa.Column('user_query', sa.Text(), nullable=False),
        sa.Column('output_type', sa.Text(), nullable=False),
        sa.Column('response_json', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column('sources_json', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column('related_files_json', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column('include_email', sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column('include_deck', sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column('source_quality_note', sa.Text(), nullable=True),
        sa.Column('company_context_json', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column('pptx_filename', sa.Text(), nullable=True),
        sa.Column('eml_filename', sa.Text(), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint('session_id', 'turn_index', name='uq_session_turn'),
    )
    op.create_index('idx_messages_session', 'messages', ['session_id'])
    op.create_index('idx_messages_created', 'messages', [sa.text('created_at DESC')])


def downgrade() -> None:
    op.drop_table('messages')
    op.drop_table('conversations')
    op.drop_table('crawled_pages')
    op.drop_table('ingested_documents')
